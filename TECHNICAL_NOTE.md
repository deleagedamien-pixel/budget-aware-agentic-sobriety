# Technical Note: Budget-Aware Agentic Sobriety
> Version française : [TECHNICAL_NOTE_FR.md](TECHNICAL_NOTE_FR.md)

**Lazy Orthogonal Gating, Fixed-Anchor Drift Detection, and Configurable Reserve Abstention under Finite Resources**

**Author:** Damien Déléage (`deleagedamien@gmail.com`)  
**Date:** December 2026  
**License:** Apache-2.0  
**Implementation:** `sobriety_controller.py`, `benchmarks.py`, `test_controller.py` (Python >= 3.10 standard library only)

---

## 1. Problem Formulation

Consider a discrete-time sequential decision agent executing over horizon $t \in \{0, \dots, T-1\}$ with a finite resource envelope $B_0 > 0$ (compute, tokens, or energy). At each step $t$, executing an action costs $c_{\text{act}} > 0$ and yields reward $g_t > 0$ if safe, or incurs an asymmetric Type-II failure utility penalty $C_{\text{II}} \gg C_{\text{I}}$ plus a remediation budget loss $b_{\text{crash}} > 0$ if a critical error occurs. Abstaining or halting incurs a reversible Type-I missed-service penalty $C_{\text{I}}$.

The agent observes a cheap primary risk probe $s_{\text{prim},t} \in [0, 1]$ at cost $c_{\text{probe}}$ and may optionally invoke an expensive orthogonal verifier $s_{\text{orth},t} \in [0, 1]$ at cost $c_{\text{orth}} \gg c_{\text{probe}}$. Under finite $B_0$, three coupled failure mechanisms arise:

1. **Over-monitoring drain:** unconditional verification reduces the number of executable actions or triggers premature budget depletion.
2. **Sliding-anchor drift absorption:** updating a baseline mean via EWMA incorporates gradual distribution drift into the nominal reference, masking rising failure probability.
3. **Unbounded depletion:** continuing to act until $B_t = 0$ leaves zero margin for orderly termination, state preservation, or human handoff.

---

## 2. Three-Invariant Controller & Operating-Envelope Pre-Screen

`SobrietyController` combines three minimal mechanisms under strict non-negative budget accounting ($B_t \ge 0$):

1. **Alert-Aware Lazy Reflexive Gating:** when nominal (`alert_active == False`), the orthogonal verifier is invoked iff $s_{\text{prim},t} > \tau_{\text{trig}}$, $S_t > 0.65\,h$, or $t \equiv 0 \pmod{H}$ (heartbeat $H=6$). When already in alert (`alert_active == True`), expensive audits are suppressed while $s_{\text{prim},t} > \tau_{\text{trig}}$ and triggered only on heartbeat or when $s_{\text{prim},t} \le \tau_{\text{trig}}$ to confirm recovery. When audited, the fused risk signal is $z_t = (1 - w)\,s_{\text{prim},t} + w\,s_{\text{orth},t}$ ($w = 0.70$); otherwise $z_t = s_{\text{prim},t}$.
2. **Fixed-Anchor CUSUM + 2-Step Hysteresis:** given a fixed reference $\mu_{\text{ref}}$ calibrated strictly on a held-out calibration split, the one-sided statistic updates as $S_t = \max(0, S_{t-1} + z_t - \mu_{\text{ref}})$ (with decay $\delta = 0.08$ on abstention steps). Alert engages when $S_t \ge h$ or $z_t \ge \mu_{\text{ref}} + \Delta_{\text{hi}}$, and clears only after 2 consecutive calm steps ($S_t \le 0.45\,h$ and $z_t < \mu_{\text{ref}} - 0.02$). On real non-stationary series, raw inputs are normalized exclusively via strictly causal shifted scale estimators ($\sigma_t$ computed on $[0, \dots, t-1]$ or $[t-w, \dots, t-1]$ with zero `.bfill()`).
3. **Configurable Reserve Floor (`reserve_ratio`) & Terminal `HALT`:** if executing an action would breach $B_{\text{res}} = \rho_{\text{res}} B_0$, the controller emits `Action.HALT` with `reliable=False` and zero subsequent resource expenditure. Setting $\rho_{\text{res}} = 0.0$ maximizes net utility; setting $\rho_{\text{res}} = 0.20$ guarantees an 80/20 safety floor.

### Empirical Operating-Envelope Pre-Screen

Before deployment, `screen_operating_envelope(auroc_prim, error_corr, has_temporal_drift)` evaluates two calibration-split diagnostics:
* **Primary probe discrimination (`AUROC(s_prim) >= 0.70`):** below `0.70`, lazy gating misses confident errors and must be disabled (`lazy_gating=False`).
* **Verifier independence (`rho_hat < 0.50`):** above `0.50`, generator and verifier share blind spots; external LLM auditing loses leverage over calibrated primary thresholding or a deterministic non-LLM oracle.

---

## 3. Experimental Protocol & Fairness Guarantees

All experiments execute identically via `python benchmarks.py --suite all --data-dir ./data`:
* **Equal sensor pricing:** all policies pay `c_probe = 0.003` and `c_orth = 0.08` (no hidden discount).
* **Equal information:** `B4_Fair_Full_CUSUM_EWMA` observes the same fused `(s_prim, s_orth)` signal as the three-invariant controller.
* **Clean terminal `HALT`:** zero spending after exhaustion (`Min Final_Budget == 0.0000` asserted globally).
* **Strict calibration/test separation:** all hyperparameters for `3_Invariants_Full`, `B1`, and `B4` are tuned with the same utility objective on the calibration split and frozen for unseen OOS testing.
* **Automated invariant verification (`test_controller.py`):** 8 unit tests verify non-negative budget, 80/20 reserve integrity, alert-aware lazy parsimony, 2-step hysteresis without chatter, slow-drift capture, zero future leakage via future-mutation tests, operating-envelope routing, and bit-for-bit determinism.

---

## 4. Out-of-Sample Quantitative Results

### 4.1 Suite 1: Stratified Synthetic Benchmark (50 unseen seeds x 4 regimes = 200 episodes)

Budget `95.0`, $C_{\text{I}} = 0.25$, $C_{\text{II}} = 18.0$, $b_{\text{crash}} = 4.0$, calibration seeds `0..14`, test seeds `1000..1049` with Common Random Numbers:

| Policy | Net Util | Std | Cov% | Crit Err | Err% | Ctrl Ovh% | Audit% | Final Budg | Safe% | Res% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abl_No_Reserve_80_20` (0%) | **110.31** | 35.72 | 56.7 | **0.03** | **0.04** | **4.13** | 28.7 | 20.2 | **100.0** | 50.0 |
| `B4_Fair_Full_CUSUM_EWMA` | 103.89 | 38.51 | 61.5 | 0.97 | 1.32 | 9.38 | 75.7 | 6.6 | 79.5 | 22.0 |
| `B1_Calibrated_Primary_Thresh` | 102.09 | 49.22 | 60.3 | 0.91 | 1.26 | 0.45 | 0.0 | 15.0 | 85.0 | 38.0 |
| `3_Invariants_Full` (20%) | **93.21** | **19.56** | 49.6 | **0.03** | **0.04** | **4.22** | **25.5** | **29.7** | **100.0** | **100.0** |
| `Abl_EWMA_Anchor` (20%) | 90.76 | 24.63 | 53.4 | 0.62 | 0.98 | 3.84 | 25.2 | 22.9 | 94.0 | 89.5 |
| `Abl_No_Lazy_Gating` (20%) | 90.20 | 17.40 | 48.4 | 0.02 | 0.03 | 12.13 | 77.1 | 26.5 | 100.0 | 100.0 |
| `B2_Fixed_Duty_Cycle` | 37.26 | 111.68 | 59.4 | 4.21 | 5.92 | 0.00 | 0.0 | 3.8 | 50.0 | 0.0 |
| `B3_Random_Abstention` | 20.21 | 112.06 | 55.4 | 4.50 | 6.77 | 0.00 | 0.0 | 7.7 | 50.0 | 19.0 |

### 4.2 Suite 2: Real Multi-Scale Economic & Financial Shocks (FRED, 40% Cal / 60% OOS)

All sensors strictly lagged (`t-1 -> t`), adimensional budget $B_0 = 0.80\,T_{\text{OOS}}$, `B3` averaged over `N = 200` seeds:

* **R3 — Financial Weekly (`NASDAQCOM` + `VIXCLS`, OOS 2005–2026, $T=1,125$, 63 crashes):** `Abl_No_Reserve_80_20` ranks **#1** (`+339.7`, `3.56%` err, `5.88%` ovh) and `3_Invariants_Full` ranks **#2** (`+329.5`, `3.14%` err, `6.11%` ovh, `20.1%` reserve intact), beating `B1` (`+300.5`), `Abl_No_Lazy_Gating` (`+285.0`), `B4` (`+279.5`), `Abl_EWMA_Anchor` (`+187.5`), and `B0` (`+178.1`).
* **R2 — US Industrial Monthly (`INDPRO` + `UNRATE` + `FEDFUNDS`, OOS 1984–2026, $T=503$, 24 crashes):** `B1` achieves `+323.7` (`2.47%` err), `Abl_No_Reserve_80_20` achieves `+313.5` (`2.24%` err, `+38.5` pts over `B4`), and `3_Invariants_Full` achieves `+274.2` with the lowest error rate among lazy/baseline policies (`1.71%`, 5 errors vs. 8 for `B4` and 9 for `B1`), cutting audits by `70%` (`22.3%` vs. `75.9%`) and preserving `20.1%` reserve.
* **R1 — US Macro Quarterly (`GDPC1` + `UNRATE` + `CPIAUCSL`, OOS 1981–2026, $T=180$, 15 crashes — boundary case):** `B1` (`+98.3`, `4.07%` err) and `Abl_EWMA_Anchor` (`+64.5`, `3.41%` err) outperform `3_Invariants_Full` (`+7.6`, `6.98%` err) due to noisy `|d_infl|` proxy and a calmer OOS regime (`8.3%` vs. `14.3%` recessions).

### 4.3 Suite 3: Real Frontier LLM Traces + Orthogonal Verifier (Atlas v2)

Three models evaluated on disjoint 40/60 stratified MMLU pools ($T_{\text{OOS}} = 150$, 36 non-stationary episodes across Calm, Abrupt OOD, and Gradual Drift; $g = 1.50$, $C_{\text{II}} = 8.0$, $b_{\text{crash}} = 2.5$):

* **Pair 1 (`openai/gpt-5.4-nano`, AUROC `0.582` -> `anthropic/claude-opus-4-5`, $\hat{\rho} = +0.198$, catch `92.7%`):** Lazy gating fails (`3_Invariants_Full` `-56.5`, `21.77%` err); full orthogonal auditing succeeds (`B4` `+82.7`, `4.79%` err; `Abl_No_Lazy_Gating` `+41.3`, `4.52%` err, `94.4%` reserve).
* **Pair 2 (`openai/gpt-5.4-nano`, AUROC `0.582` -> `google/gemini-3.1-pro`, $\hat{\rho} = +0.177$, catch `92.9%`):** Exact replication (`3_Invariants_Full` `-63.8`, `23.11%` err vs. `B4` `+81.9`, `5.03%` err; `Abl_No_Lazy_Gating` `+48.9`, `4.63%` err, `100.0%` reserve).
* **Pair 3 (`anthropic/claude-opus-4-5`, AUROC `0.798` -> `google/gemini-3.1-pro`, $\hat{\rho} = +0.599$, catch `43.8%`):** Lazy gating again beats continuous auditing (`Abl_No_Reserve` `+126.7` > `B4` `+120.9` with `47%` fewer audits; `3_Invariants_Full` `+92.9` > `Abl_No_Lazy_Gating` `+86.2` with `49%` fewer audits), while high inter-model correlation (`+0.599`) favors calibrated primary thresholding (`B1`, `+132.0`).

---

## 5. Limitations & Data Provenance

1. **Permanent benign regime shifts:** fixed anchors prevent drift blindness during degradation but remain conservative if OOS is calmer than calibration (`R1`).
2. **Correlated LLM verifiers:** frontier LLMs share blind spots ($\hat{\rho} \approx 0.60$ observed); strong generators require deterministic or non-LLM verifiers.
3. **Pure i.i.d. streams:** without temporal persistence, 2-step hysteresis imposes unnecessary coverage drag compared to stateless selective prediction.
4. **Provenance:** FRED (`GDPC1`, `UNRATE`, `CPIAUCSL`, `INDPRO`, `FEDFUNDS`, `NASDAQCOM`, `VIXCLS`) and Cacioli (2026), *The Metacognitive Profile Atlas*, arXiv:2605.06673v2 (CC BY 4.0).
