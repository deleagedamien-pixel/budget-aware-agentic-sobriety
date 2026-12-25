# Budget-Aware Agentic Sobriety

> Version française : [README_FR.md](README_FR.md)

**A zero-dependency Python controller that decides when an AI agent should act, ask a second verifier, abstain, or stop cleanly to protect a fixed resource budget.**

**Author:** Damien Déléage (`deleagedamien@gmail.com`) | **License:** Apache-2.0 | **Requires:** Python >= 3.10 (standard library only)

---

## 1. The Problem in 3 Sentences

An autonomous agent working under a fixed budget (tokens, API dollars, compute, or energy) has to decide on every **step** (one task, query, or tool call) whether to execute an **action** or abstain. Calling a second, independent checker (**orthogonal verifier**) on every step drains the budget, while skipping checks during a model degradation causes expensive failures (**crashes** — e.g., bad tool calls, wrong trades, or confident hallucinations). `SobrietyController` sits in front of your agent loop to run the expensive checker only when needed, pause automatically during persistent drift, and stop cleanly before a protected budget reserve is spent.

### Plain-Language Glossary
* **Step / Action / Crash:** One incoming task (`step`). Executing it (`Action.ACT`) earns a gain if correct, or causes a `crash` (high penalty + remediation budget loss `crash_budget_hit`) if wrong. Choosing `Action.ABSTAIN` skips execution at a small reversible cost.
* **Primary probe (`sp`) vs. Orthogonal verifier (`so`):** Both are risk scores in `[0, 1]` (`0` = safe, `1` = risky). `sp` is cheap and computed on every step (e.g., `1 - generator_confidence`). `so` is expensive and only called when the controller asks for it (e.g., a second model, a schema check, or an independent sensor).
* **Bounded CUSUM (fixed anchor):** A running score that adds up upward risk shifts above a fixed calibration baseline (`mu_ref`), capped at `cusum_max` so recovery stays fast after a long outage.
* **Reserve floor (`reserve_ratio`):** A protected fraction of the total budget (e.g., `0.20` = 20%) reserved for clean shutdown, rollback, or human handoff.

---

## 2. When to Use It — and When NOT to Use It

Before deploying, run `screen_operating_envelope()` (or let `calibrate_controller()` run it for you) on a labeled calibration split:

| Your Regime | What Happens | What `screen_operating_envelope` Recommends |
| :--- | :--- | :--- |
| Primary probe discriminates well (`AUROC >= 0.70`), verifier errors are low-correlation (`rho < 0.50`), and drift/shocks persist | **Sweet spot:** lazy verification cuts audits by ~55–68% while protecting safety and reserve | Full controller (`use_orthogonal_verifier=True`, `lazy_gating=True`, `use_temporal_cusum=True`) |
| Primary probe is weak (`AUROC < 0.70`), verifier is independent (`rho < 0.50`) | Lazy gating misses confident errors (observed on `gpt-5.4-nano`) | Disable lazy gating (`lazy_gating=False`) and audit every step, or improve the primary probe |
| Verifier makes the same mistakes as the generator (`rho >= 0.50`) | External LLM auditing wastes budget (observed on `Claude Opus 4.5 -> Gemini 3.1 Pro`) | Disable external LLM audits (`use_orthogonal_verifier=False`); use the primary signal or a deterministic non-LLM oracle (code runner, parser, rules) |
| Pure i.i.d. requests with no persistent drift, or cheap symmetric errors | Temporal memory adds unnecessary abstention drag | Stateless selective prediction (`use_temporal_cusum=False`) |
| Environment permanently gets calmer than calibration | A fixed anchor stays over-conservative (observed on FRED `R1`) | Recalibrate explicitly offline on verified recent data (do not silently adapt online) |

---

## 3. Quick Start & Complete Runnable Example

### Install
No `pip install` required — pure Python >= 3.10 standard library:

```bash
git clone [https://github.com/deleagedamien-pixel/budget-aware-agentic-sobriety](https://github.com/deleagedamien-pixel/budget-aware-agentic-sobriety).git
cd budget-aware-agentic-sobriety
python example_agent.py
python -m unittest discover -v
```

To embed in your own project, copy `sobriety_controller.py` into your codebase.

### Minimal Agent Loop (End-to-End)

```python
from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    llm_risk_signals,
)

cfg = ControllerConfig(
    budget_cap=45.0,          # Total budget for this session
    reserve_ratio=0.20,       # Protect 20% (= 9.0) as an untouchable floor
    c_action=1.0,             # Cost of executing one agent action
    c_cheap_probe=0.003,      # Cost of reading the primary risk signal
    c_orth_audit=0.08,        # Cost of invoking the orthogonal verifier
    max_crash_budget_hit=2.5, # Worst-case crash remediation cost (provisioned before ACT)
    mu_ref=0.25,              # Calibrated nominal risk baseline (see Section 4)
    cusum_hi=0.45,            # Calibrated drift alert threshold
)
ctrl = SobrietyController(cfg)

for task in incoming_tasks:
    # 1. Run your generator (returns answer + confidence in [0, 1] or [0, 100])
    gen_ans, gen_conf = run_generator(task)
    sp, _ = llm_risk_signals(gen_conf)

    # 2. Only call the expensive verifier when the controller asks for it
    so = None
    if ctrl.should_audit(sp):
        ver_ans, ver_conf = run_verifier(task)
        _, so = llm_risk_signals(gen_conf, gen_ans, ver_ans, ver_conf)

    # 3. Ask the controller: ACT, ABSTAIN, or HALT
    decision = ctrl.decide(sp=sp, so=so)

    if decision.action == Action.HALT:
        # HALT is terminal until ctrl.reset() is called for a new budget window
        trigger_safe_handoff(budget_left=decision.budget_remaining)
        break
    elif decision.action == Action.ABSTAIN:
        defer_to_human_or_fallback(task, reason=decision.reason)
    else:
        crashed = execute_action(gen_ans)
        if crashed:
            ctrl.record_outcome(is_crash=True, crash_budget_hit=2.5)

# When a fresh budget window opens:
ctrl.reset()
```

See [`example_agent.py`](example_agent.py) for a full self-contained runnable simulation showing calibration, crisis abstention, 2-step recovery, protected reserve `HALT`, and `reset()`.

---

## 4. Calibrating on Your Own Data

Default parameters (`mu_ref=0.36`, `cusum_hi=0.60`) come from the synthetic benchmark and **must not** be copied blindly to production. Use `calibrate_controller()` on a labeled historical split (strictly disjoint from live evaluation):

```python
from sobriety_controller import (
    ControllerConfig,
    calibrate_controller,
    compute_auroc,
    compute_error_correlation,
    llm_risk_signals,
)

# Historical calibration logs: lists of (gen_conf, gen_ans, gen_ok, ver_ans, ver_conf, ver_ok)
cal_sp, cal_so = [], []
for gen_conf, gen_ans, _, ver_ans, ver_conf, _ in calibration_logs:
    sp, so = llm_risk_signals(gen_conf, gen_ans, ver_ans, ver_conf)
    cal_sp.append(sp)
    cal_so.append(so)

gen_ok = [row[2] for row in calibration_logs]
ver_ok = [row[5] for row in calibration_logs]

# Optional: inspect diagnostics directly
auroc = compute_auroc(gen_ok, [1.0 - s for s in cal_sp])
rho = compute_error_correlation(gen_ok, ver_ok)

# Calibrate thresholds AND automatically wire the operating-envelope flags
cal = calibrate_controller(
    s_prim=cal_sp,
    is_crash=[not ok for ok in gen_ok],
    s_orth=cal_so,
    ver_correct=ver_ok,
    base_config=ControllerConfig(budget_cap=95.0, reserve_ratio=0.20, max_crash_budget_hit=2.5),
    gain=1.5,
    c_type1_abstain=0.25,
    c_type2_crash=10.0,
    crash_budget_hit=2.5,
    has_temporal_drift=True,
)
ctrl = SobrietyController(cal.config)  # Ready to deploy
```

When `ver_correct` is supplied, `calibrate_controller()` automatically computes `AUROC` and `rho`, runs `screen_operating_envelope()`, and wires `use_orthogonal_verifier`, `lazy_gating`, and `use_temporal_cusum` into `cal.config`.

---

## 5. API Reference (`sobriety_controller.py`)

* **`ControllerConfig(...)`**: Immutable configuration dataclass. Key fields: `budget_cap`, `reserve_ratio` (`0.0` to `< 1.0`), `c_action`, `c_cheap_probe`, `c_orth_audit`, `max_crash_budget_hit`, `mu_ref`, `cusum_hi`, `cusum_max` (anti-windup cap, defaults to `cusum_hi`), `hyst_steps` (default `2`), `use_orthogonal_verifier`, `lazy_gating`, `use_temporal_cusum`.
* **`SobrietyController(cfg)`**:
  * `should_audit(sp: float) -> bool`: Returns `True` iff the orthogonal verifier should be called on this step (always `False` if halted or `use_orthogonal_verifier=False`).
  * `decide(sp: float, so: float | None = None, act_cost: float | None = None) -> Decision`: Updates state and returns a `Decision`. **`Action.HALT` is terminal** (zero cost on subsequent steps) until `reset()` is called.
  * `record_outcome(is_crash: bool, crash_budget_hit: float = 0.0) -> None`: Deducts post-action remediation cost. Clamps budget at `>= 0.0`; flags `reserve_breached = True` and halts if an unmodeled crash exceeds `max_crash_budget_hit`.
  * `status() -> dict` / `reset() -> None`: Inspect metrics (`budget`, `reserve_intact`, `reserve_breached`, `audit_steps`, `halted`) or start a new budget window.
* **`Decision`**: Frozen dataclass with `action` (`Action.ACT` / `ABSTAIN` / `HALT`), `reliable` (`True` only on `ACT`), `did_audit`, `ctrl_cost`, `signal`, `cusum`, `budget_remaining`, `reason`.
* **`llm_risk_signals(gen_confidence, gen_answer=None, ver_answer=None, ver_confidence=None)`**: Converts generator/verifier outputs into `(sp, so)` in `[0, 1]`.
* **`screen_operating_envelope(auroc_prim, error_corr, has_temporal_drift=True)`**: Returns `OperatingEnvelopeReport` with `.status`, `.rationale`, and `.controller_flags()` ready to unpack into `ControllerConfig(**report.controller_flags())`.
* **`compute_auroc(...)`**, **`compute_error_correlation(...)`**, **`calibrate_controller(...)`**, **`causal_rolling_std(...)`**, **`causal_expanding_std(...)`**.

---

## 6. Benchmark Summary (v3, Equal-Reserve Comparison)

All numbers below are reproduced offline via `python benchmarks.py --suite all --data-dir ./data`. Every policy with a 20% reserve achieved **100.0% reserve integrity (0 breaches)** across all runs. Full 11-policy tables and verifier-cost sensitivity (`c_orth` in `0.08 / 0.50 / 1.00`) are in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

| Benchmark (Out-of-Sample) | `3_Invariants_Full` (20% res) | `B1_With_Reserve_20` (20% res) | `B4_With_Reserve_20` (20% res) | `Abl_No_Reserve` (0% res) | Best 0%-Reserve Baseline | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Suite 1: Synthetic** *(200 unseen eps)* | **+88.58** *(0.04% err, 24.8% aud, 100% safe)* | +85.33 *(1.09% err, 90.5% safe)* | +82.48 *(1.09% err, 54.6% aud, 99% safe)* | **+110.35 (#1)** *(0.04% err, 100% safe)* | `B1` +102.09 *(1.26% err, 85% safe)* | Wins both at 0% reserve and at 20% reserve; 20% reserve trades `-21.8` util for 100% floor guarantee and half the variance (`Std 15.6` vs `35.8`) |
| **Suite 2 / R3: Financial Weekly** *(T=1,125)* | **+264.1** *(3.64% err, 24.2% aud)* | +182.7 *(4.46% err)* | +128.2 *(4.62% err, 53.6% aud)* | **+371.6 (#1)** *(3.85% err, 31.0% aud)* | `B1` +300.5 *(4.47% err)* | Clear #1 at both 0% (`+71` vs `B1`) and 20% (`+81` vs `B1_Res`, `+136` vs `B4_Res`) |
| **Suite 2 / R2: Industrial Monthly** *(T=503)* | +289.8 *(1.37% err, 23.3% aud)* | **+341.1** *(0.99% err)* | +322.9 *(0.71% err, 68.6% aud)* | +293.6 *(2.54% err)* | `B4` **+371.4** *(1.42% err)* | **Underperforms** calibrated `B1_Res` and `B4`; still beats `B0` (+214.3) and `Abl_No_Lazy` (+283.2) with 69% fewer audits |
| **Suite 2 / R1: Macro Quarterly** *(T=180)* | +24.9 *(5.75% err)* | **+90.1** *(3.06% err)* | +47.6 *(4.71% err)* | +35.5 *(6.14% err)* | `B1` **+98.3** *(4.07% err)* | **Boundary failure:** noisy inflation proxy + calmer OOS period than calibration |
| **Suite 3: `gpt-5.4-nano` -> `Opus 4.5`** *(AUROC 0.582)* | -54.3 *(21.4% err)* | -64.4 *(26.9% err)* | **+64.6** *(4.31% err, 73.2% aud)* | -66.9 *(22.6% err)* | `B4` **+92.7** *(4.23% err)* | **Pre-screen flags `USE_FULL_ORTHOGONAL_AUDIT`** (`Abl_No_Lazy` gets `+48.0`, `4.45%` err) |
| **Suite 3: `gpt-5.4-nano` -> `Gemini 3.1 Pro`** *(AUROC 0.582)* | -62.3 *(22.9% err)* | -51.7 *(20.9% err)* | **+66.6** *(4.10% err, 73.3% aud)* | -75.0 *(23.8% err)* | `B4` **+92.6** *(4.32% err)* | Same replication (`Abl_No_Lazy` gets `+50.6`, `4.72%` err) |
| **Suite 3: `Opus 4.5` -> `Gemini 3.1 Pro`** *(rho +0.599)* | +88.9 *(2.58% err, 28.8% aud)* | **+99.7** *(1.88% err)* | +80.8 *(2.94% err, 55.2% aud)* | +127.2 *(2.39% err)* | `B1` **+132.0** *(2.52% err)* | **Pre-screen flags `VERIFIER_CORRELATED`**; `B0_Always_Act` (`+107.7`) also beats `3_Invariants_Full` (`+88.9`), confirming external LLM auditing should be disabled here |

*Definitions:* `Safe%` = fraction of episodes with `<= 2` critical errors and zero bankruptcy. `Ovh%` = `100 * total_control_cost / total_action_cost`.

---

## 7. Known Limits & Honest Caveats

1. **Reserve floor guarantee requires declaring `max_crash_budget_hit`:** `decide()` provisions `max_crash_budget_hit` before every `ACT` and checks `reserve_floor` before `ABSTAIN`. As long as real crashes stay `<= max_crash_budget_hit`, the floor is mathematically guaranteed. If an unexpected external crash exceeds `max_crash_budget_hit`, `record_outcome()` deducts the true loss, sets `reserve_breached = True`, and halts.
2. **Recovery speed vs. `cusum_max`:** With the default anti-windup cap (`cusum_max = cusum_hi`), recovery from an arbitrarily long crisis takes `hyst_steps` (2) consecutive calm steps once the signal drops below `mu_ref - sig_lo_delta`. Increasing `cusum_max` intentionally slows recovery.
3. **FRED CSVs are static revised series:** Suite 2 enforces strict `t-1 -> t` lagging and zero `.bfill()`, verified by a future-mutation unit test, but the bundled FRED CSVs contain final revised values rather than real-time ALFRED release vintages and publication lags.
4. **Synthetic verifier quality:** In Suite 1, `s_orth` is the latent risk plus Gaussian noise (`std=0.10`), representing a strong low-noise oracle. Suite 3 deliberately stress-tests the opposite regime using real noisy/correlated LLM traces.
5. **Realistic LLM verifier cost:** The base ratio `c_orth_audit = 0.08` vs. `c_action = 1.0` models a lightweight verifier or a high-value downstream action. When a frontier LLM verifies a cheap generator at `c_orth_audit = 0.50` or `1.00`, continuous auditing overhead reaches `103%–210%` of action cost and reserve-protected continuous auditing drops near break-even (see sensitivity tables in [`BENCHMARKS.md`](BENCHMARKS.md)).
6. **Offline single-turn LLM traces:** Suite 3 replays real item-level MMLU traces from Cacioli (2026) under simulated non-stationary regimes rather than a live multi-turn tool-use agent.

---

## Repository Layout

```text
budget-aware-agentic-sobriety/
├── sobriety_controller.py      # Production controller, llm_risk_signals, calibrate_controller, pre-screen
├── example_agent.py            # Complete runnable agent demo (zero API keys, zero dependencies)
├── benchmarks.py               # Reproducible runner for Suites 1 (synthetic), 2 (FRED), and 3 (LLMs)
├── test_controller.py          # 13-test zero-dependency unittest suite (invariants + adversarial tests)
├── README.md / README_FR.md    # Developer guide (English & French)
├── BENCHMARKS.md / _FR.md      # Full 11-policy tables & verifier-cost sensitivity (English & French)
├── TECHNICAL_NOTE.md / .pdf    # Technical note (English, Markdown & PDF)
├── TECHNICAL_NOTE_FR.md / .pdf # Technical note (French, Markdown & PDF)
├── requirements.txt / _FR.txt  # Zero external dependencies (Python >= 3.10 stdlib only)
├── .github/workflows/ci.yml    # Automated GitHub Actions CI (unit tests + example_agent.py)
├── .gitignore
├── LICENSE                     # Apache-2.0
└── data/
    ├── README.md               # Data provenance & CC BY 4.0 / FRED attribution
    ├── GDPC1.csv ... VIXCLS.csv
    └── llm_*.csv
```

## Data Attribution
* **Suite 2:** Federal Reserve Economic Data (**FRED**, Federal Reserve Bank of St. Louis, [https://fred.stlouisfed.org](https://fred.stlouisfed.org)).
* **Suite 3:** **Metacognitive Profile Atlas v2** (Cacioli, J. P., 2026, *arXiv:2605.06673v2*, [https://github.com/synthiumjp/metacognitive-profile-atlas](https://github.com/synthiumjp/metacognitive-profile-atlas)), CC BY 4.0.
