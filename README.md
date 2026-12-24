# Budget-Aware Agentic Sobriety
> Version française : [README_FR.md](README_FR.md)

**Lazy Orthogonal Gating, Fixed-Anchor Drift Detection, and Configurable Reserve Abstention under Finite Resources**

**Author:** Damien Déléage  
**Contact:** `deleagedamien@gmail.com` *(French preferred for direct correspondence)*  
**License:** Apache-2.0  
**Dependencies:** None (`Python >= 3.10`, standard library only)

---

## Overview

Sequential decision loops and LLM-based agents operating under finite compute, token, or energy budgets face three coupled failure modes:

1. **Unbounded verification overhead:** invoking an expensive orthogonal verifier on every step drains action capacity.
2. **Sliding-window drift blindness:** adaptive baselines such as EWMA absorb gradual distribution drift into the nominal reference, delaying abstention until critical errors accumulate.
3. **Asymmetric failure risk under finite budgets:** running until zero budget leaves no safety floor for clean termination, rollback, or human handoff when an irreversible Type-II error is much costlier than a reversible Type-I abstention.

This repository provides a minimal, zero-dependency controller (`SobrietyController`), an empirical pre-screening utility (`screen_operating_envelope`), an automated unit-test suite (`test_controller.py`), and three methodologically fair out-of-sample benchmarks spanning **synthetic regimes**, **real multi-scale economic/financial shocks**, and **real frontier LLM inference traces**.

Crucially, the repository reports **both where the controller dominates and where it fails**, establishing an explicit empirical operating envelope rather than cherry-picked wins.

---

## Core Architecture

`sobriety_controller.py` implements three composable invariants plus a pre-deployment operating-envelope check:

1. **Alert-Aware Lazy Reflexive Gating:** queries the expensive orthogonal verifier (`s_orth`) only when the cheap primary probe (`s_prim`) crosses a trigger threshold, CUSUM accumulates, or a periodic heartbeat fires. While already in an active alert state, expensive audits are skipped unless `s_prim` signals potential recovery or a heartbeat fires.
2. **Fixed-Anchor CUSUM + 2-Step Hysteresis:** accumulates upward shifts relative to a non-adaptive reference (`mu_ref`) calibrated strictly on a held-out prefix, paired with causal scale normalization (`causal_rolling_std` / `causal_expanding_std`, zero future leakage) and a 2-step calm confirmation window before resuming action.
3. **Configurable Reserve Floor & Clean Terminal Halt (`Action.HALT`, `reliable=False`):** exposes `reserve_ratio` as an explicit Pareto risk-insurance knob (`0.0` for maximum utility under safety; `0.20` for a strict 80/20 active-to-reserve split) with zero post-halt spending and a hard non-negative budget invariant.

### Minimal Usage

```python
from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    screen_operating_envelope,
)

# 1. Pre-screen operating envelope on calibration split
report = screen_operating_envelope(auroc_prim=0.80, error_corr=0.20, has_temporal_drift=True)
cfg = ControllerConfig(
    budget_cap=95.0,
    reserve_ratio=0.20,  # 0.0 for utility-max, 0.20 for 80/20 protected reserve
    lazy_gating=report.lazy_gating_allowed,
)
ctrl = SobrietyController(cfg)

# 2. Online step loop
sp = 0.22  # cheap primary risk signal in [0, 1]
so = 0.19 if ctrl.should_audit(sp) else None  # invoke expensive verifier only if gated
decision = ctrl.decide(sp=sp, so=so)

if decision.action == Action.ACT:
    ctrl.record_outcome(is_crash=False, crash_budget_hit=4.0)
```

---

## Methodological Controls

Every benchmark in `benchmarks.py` enforces strict fairness across all controllers and baselines:

* **Identical sensor pricing:** every policy pays the exact same cost for reading the cheap probe (`c_cheap_probe = 0.003`) and invoking the orthogonal verifier (`c_orth_audit = 0.08`). Control overhead (`Ovh%`) is measured, never hardcoded.
* **Information parity:** full-monitoring baseline `B4_Fair_Full_CUSUM_EWMA` receives the exact same fused `(s_prim, s_orth)` signal as the three-invariant controller.
* **Clean terminal `HALT`:** all policies stop spending upon budget exhaustion (`Min Final_Budget == 0.0000` asserted across every run).
* **Strict Calibration / Out-of-Sample Split:** all thresholds (`3_Invariants_Full`, `B1`, `B4`) are calibrated using the same utility objective strictly on the calibration split (seeds `0..14` for synthetic; chronological first 40% for real series; disjoint 40% item pool for LLMs) and frozen for unseen OOS evaluation.
* **Zero future leakage:** real time-series features use strictly lagged `t-1 -> t` observables with zero `.bfill()`, verified by a future-mutation unit test.
* **Full ablations:** `Abl_No_Reserve_80_20` (`reserve_ratio = 0%`), `Abl_No_Lazy_Gating` (continuous audit), and `Abl_EWMA_Anchor` (sliding reference) isolate each invariant *ceteris paribus*.

---

## Benchmark Results (Out-of-Sample)

### Suite 1 — Stratified Synthetic Benchmark (50 unseen seeds x 4 regimes = 200 episodes)

Regimes: `Nominal_Stationary`, `Abrupt_Shift`, `Slow_Drift`, `Delayed_Reward_Trap` (equal budget `95.0`, Common Random Numbers, Type-I abstention cost `0.25` vs. Type-II crash cost `18.0`).

| Policy | Net Util | Std | Cov% | Crit Err / ep | Err% | Ctrl Ovh% | Audit% | Final Budg | Safe% | Reserve% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Abl_No_Reserve_80_20`** (`reserve=0%`) | **110.31** | 35.72 | 56.7% | **0.03** | **0.04%** | **4.13%** | 28.7% | 20.2 | **100.0%** | 50.0% |
| `B4_Fair_Full_CUSUM_EWMA` (calibrated) | 103.89 | 38.51 | 61.5% | 0.97 | 1.32% | 9.38% | 75.7% | 6.6 | 79.5% | 22.0% |
| `B1_Calibrated_Primary_Thresh` | 102.09 | 49.22 | 60.3% | 0.91 | 1.26% | 0.45% | 0.0% | 15.0 | 85.0% | 38.0% |
| **`3_Invariants_Full`** (`reserve=20%`) | **93.21** | **19.56** | 49.6% | **0.03** | **0.04%** | **4.22%** | **25.5%** | **29.7** | **100.0%** | **100.0%** |
| `Abl_EWMA_Anchor` (`reserve=20%`) | 90.76 | 24.63 | 53.4% | 0.62 | 0.98% | 3.84% | 25.2% | 22.9 | 94.0% | 89.5% |
| `Abl_No_Lazy_Gating` (`reserve=20%`) | 90.20 | 17.40 | 48.4% | 0.02 | 0.03% | 12.13% | 77.1% | 26.5 | 100.0% | 100.0% |
| `B2_Fixed_Duty_Cycle` | 37.26 | 111.68 | 59.4% | 4.21 | 5.92% | 0.00% | 0.0% | 3.8 | 50.0% | 0.0% |
| `B3_Random_Abstention` | 20.21 | 112.06 | 55.4% | 4.50 | 6.77% | 0.00% | 0.0% | 7.7 | 50.0% | 19.0% |

* **Fixed anchor vs. EWMA:** at `reserve=0%`, fixed anchor + lazy gating strictly dominates `B4` and `B1` in both utility and safety (**32x fewer critical errors**: `0.03` vs. `0.97`). On `Slow_Drift`, `B4` drops to `22.0%` safe runs (`2.98` errors/ep) while fixed anchor stays at `100.0%` (`0.10` errors/ep).
* **Lazy gating efficiency:** cuts orthogonal audits by **67%** (`77.1% -> 25.5%`) and control overhead by nearly **3x** (`12.13% -> 4.22%`; `2.11%` in nominal regime) while raising net utility (`93.21` vs. `90.20`).
* **Reserve 80/20 as a Pareto insurance knob:** holding a 20% floor costs `-17.10` utility points in calm regimes (`110.31 -> 93.21`), purchasing **100% reserve preservation** (`29.7` mean final budget) and nearly halving variance (`Std 19.56` vs. `35.72`).

---

### Suite 2 — Real Multi-Scale Non-Stationary Series (FRED, 40% Cal / 60% Unseen OOS)

Three public time series across weekly, monthly, and quarterly timescales (`1,808` unseen OOS decisions, strictly lagged `t-1 -> t`, `B3` averaged over `N = 200` seeds):

| Benchmark (OOS Period, `T`) | `3_Invariants_Full` (`20%`) | `Abl_No_Reserve` (`0%`) | `Abl_No_Lazy` (`20%`) | `B4` (CUSUM+EWMA) | `B1` (Primary Thresh) | `Abl_EWMA_Anchor` | `B0` (Always Act) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R3: Financial Weekly** *(NASDAQ+VIX, 2005–2026, `T=1,125`)* | **+329.5** *(3.14% err, Ovh 6.1%, Res YES)* | **+339.7 (#1)** *(3.56% err, Ovh 5.9%)* | +285.0 *(3.18% err, Ovh 14.3%)* | +279.5 *(4.34% err, Res no)* | +300.5 *(4.47% err, Res no)* | +187.5 *(4.34% err)* | +178.1 *(5.24% err)* |
| **R2: Industrial Monthly** *(INDPRO+UNRATE+FED, 1984–2026, `T=503`)* | **+274.2** *(**1.71% err**, Ovh 3.3%, Res YES)* | **+313.5** *(2.24% err, Ovh 3.5%)* | +284.9 *(1.08% err, Ovh 11.0%)* | +275.0 *(2.40% err, Res no)* | **+323.7 (#1)** *(2.47% err, Res no)* | +237.0 *(2.12% err)* | +214.3 *(3.71% err)* |
| **R1: Macro Quarterly** *(GDPC1+UNRATE+CPI, 1981–2026, `T=180`)* | +7.6 *(6.98% err, Res YES)* | +9.4 *(7.34% err)* | +24.3 *(5.95% err)* | +37.7 *(5.71% err)* | **+98.3 (#1)** *(4.07% err)* | +64.5 *(3.41% err)* | -5.8 *(8.33% err)* |

* **R3 (Financial Weekly, largest real test):** `Abl_No_Reserve` (#1, `+339.7`) and `3_Invariants_Full` (#2, `+329.5`) outperform every baseline (`+50.0` pts over `B4`, `+142.0` pts over `Abl_EWMA_Anchor`), cut control overhead by `2.3x` vs. continuous auditing (`6.11%` vs. `14.32%`), and preserve `20.1%` reserve.
* **R2 (Industrial Monthly):** `3_Invariants_Full` achieves the lowest error rate among lazy/baseline policies (`1.71%` vs. `2.40%` for `B4`, `2.47%` for `B1`), cuts audits by `70%` (`22.3%` vs. `75.9%`), and `Abl_No_Reserve` beats `B4` by `+38.5` pts.
* **R1 (Macro Quarterly — documented boundary case):** once contemporary leakage and `.bfill()` are removed, fixed-anchor orthogonal fusion underperforms `B1` (`+98.3`) and `Abl_EWMA_Anchor` (`+64.5`). Two causes are isolated: (i) `|d_infl|` is a noisy orthogonal proxy for GDP recessions during Volcker disinflation and 2022 inflation, and (ii) the OOS period (`8.3%` recessions) is *calmer* than the calibration window (`14.3%` recessions), favoring an adaptive baseline over a high fixed anchor.

---

### Suite 3 — Real Frontier LLM Traces + Orthogonal Verifier (Metacognitive Profile Atlas v2)

Evaluated on three real models (`openai/gpt-5.4-nano-2026-03-17`, `anthropic/claude-opus-4-5@20251101`, `google/gemini-3.1-pro-preview`) across all 3 directed `(Generator -> Verifier)` pairs, using strictly disjoint 40% calibration / 60% OOS MMLU item pools and pure black-box risk signals (`s_prim` = generator verbalized uncertainty; `s_orth` = cross-model verifier disagreement/uncertainty; non-stationary OOS summary over 36 episodes):

| Directed Pair (`Generator -> Verifier`) | Gen AUROC | Error Corr (`rho_hat`) | Verifier Catch | Pre-Screen Verdict | Best Policy (`Net Util`, `Err%`) | `3_Invariants_Full` | `Abl_No_Lazy` | `Abl_No_Reserve` |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| `gpt-5.4-nano` -> `claude-opus-4-5` | **0.582** | +0.198 | 92.7% | `USE_FULL_ORTHOGONAL_AUDIT` | `B4` (`+82.7`, `4.79%`) | `-56.5` (`21.8%`) | `+41.3` (`4.5%`) | `-68.1` (`22.8%`) |
| `gpt-5.4-nano` -> `gemini-3.1-pro` | **0.582** | +0.177 | 92.9% | `USE_FULL_ORTHOGONAL_AUDIT` | `B4` (`+81.9`, `5.03%`) | `-63.8` (`23.1%`) | `+48.9` (`4.6%`) | `-75.5` (`23.9%`) |
| `claude-opus-4-5` -> `gemini-3.1-pro` | **0.798** | **+0.599** | 43.8% | `VERIFIER_CORRELATED` | `B1` (`+132.0`, `2.52%`) | `+92.9` (`2.5%`) | `+86.2` (`2.7%`) | `+126.7` (`2.4%`) |

These real LLM traces directly validate two quantitative operating boundaries:

1. **Primary-probe gate (`AUROC >= 0.70`):** `gpt-5.4-nano` exhibits weak confidence discrimination (`AUROC = 0.582`). Lazy gating misses confident hallucinations (`-56.5` / `-63.8`), whereas full orthogonal verification (`Abl_No_Lazy_Gating` `+41.3` / `+48.9`, `B4` `+82.7` / `+81.9`) cuts error rates from `~30%` to `~4.5%`.
2. **Verifier independence gate (`rho_hat < 0.50`):** when `claude-opus-4-5` (`AUROC = 0.798`) is paired with `gemini-3.1-pro`, lazy gating again beats continuous auditing (`+92.9` vs. `+86.2` at half the audits, and `Abl_No_Reserve` `+126.7` > `B4` `+120.9`), but high inter-model error correlation (`rho_hat = +0.599`, catch rate `43.8%`) removes the leverage of external LLM auditing relative to calibrated primary thresholding (`B1` `+132.0`).

---

## Operating Envelope & Documented Failure Modes

| Regime Condition | Observed Outcome | Operational Rule (`screen_operating_envelope`) |
| :--- | :--- | :--- |
| `AUROC(s_prim) >= 0.70`, `rho_hat < 0.50`, persistent drift/shocks | **Three invariants dominate** (Synthetic `100%` safe, 32x fewer errors; R3 `#1`/`#2`, `-57%` to `-67%` audits) | Enable full `SobrietyController` (`lazy_gating=True`, choose `reserve_ratio` in `[0.0, 0.20]`) |
| `AUROC(s_prim) < 0.70` & `rho_hat < 0.50` | Lazy gating fails on confident hallucinations (`gpt-5.4-nano` pairs) | Set `lazy_gating=False` (full orthogonal audit) or upgrade primary probe |
| `rho_hat >= 0.50` (correlated LLM verifier) or noisy `s_orth` | External verifier loses leverage (`Opus <-> Gemini`, `R1` inflation proxy) | Use calibrated primary threshold (`B1`) or a deterministic non-LLM oracle |
| Pure i.i.d. stationary stream / low symmetric error cost | Temporal hysteresis adds unnecessary abstention drag | Use stateless selective prediction (no CUSUM hysteresis) |
| Permanent benign regime shift (OOS calmer than calibration) | Fixed anchor stays over-conservative (`R1` Great Moderation) | Recalibrate anchor explicitly on verified offline data (never online EWMA) |

Additional upstream negative ablations informing this design:
* **Sliding-anchor EWMA rejection:** in both controlled thermal-drift ablations and Suite 1/R3 benchmarks, replacing a fixed reference with EWMA degrades safety under slow drift.
* **Reflexive cost ceiling:** unconditional heavy self-monitoring causes budget exhaustion ("over-reflection collapse"); lazy gating raises the sustainable reflexive cost ceiling by ~50%.
* **Post-pause recovery:** gating resumption after budget replenishment behind extra multi-step confirmation collapses uptime without reducing structural Type-II failures; hysteresis belongs on anomaly recovery, not budget refill.

---

## Repository Layout & Reproducibility

```text
budget-aware-agentic-sobriety/
├── sobriety_controller.py   # Production controller, causal normalizers, operating-envelope screen
├── benchmarks.py            # Unified runner for Suites 1 (synthetic), 2 (FRED), and 3 (LLM traces)
├── test_controller.py       # 8-test zero-dependency unittest suite (causality, budget, hysteresis)
├── TECHNICAL_NOTE.md        # Full technical note (Markdown)
├── technical_note.pdf       # Full technical note (PDF)
├── requirements.txt         # Zero external dependencies (Python >= 3.10 stdlib only)
├── LICENSE                  # Apache-2.0
└── data/
    ├── README.md            # Data provenance & CC BY 4.0 / FRED attribution
    ├── GDPC1.csv ... VIXCLS.csv
    └── llm_*.csv
```

Run all unit tests and all three benchmark suites offline in a few seconds on standard CPU:

```bash
python -m unittest discover -v
python benchmarks.py --suite all --data-dir ./data
```

Individual suites can also be run separately (`--suite synthetic`, `--suite real`, `--suite llm`).

---

## Data Attribution

* **Suite 2:** Public macroeconomic and financial series from the Federal Reserve Bank of St. Louis (**FRED**, https://fred.stlouisfed.org).
* **Suite 3:** Per-model item-level traces from the **Metacognitive Profile Atlas v2** (Cacioli, J. P., 2026, *arXiv:2605.06673v2*, https://github.com/synthiumjp/metacognitive-profile-atlas), used under **CC BY 4.0**.
