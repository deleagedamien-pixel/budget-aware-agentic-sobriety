# Technical Note: Budget-Aware Agentic Sobriety (v3)

> Version française : [TECHNICAL_NOTE_FR.md](TECHNICAL_NOTE_FR.md) | PDF (FR): [TECHNICAL_NOTE_FR.pdf](TECHNICAL_NOTE_FR.pdf)

**Lazy Orthogonal Gating, Bounded Fixed-Anchor Drift Detection, and Guaranteed Reserve Abstention under Finite Resources**

**Author:** Damien Déléage (`deleagedamien@gmail.com`)
**Date:** December 2026 | **License:** Apache-2.0
**Code:** `sobriety_controller.py`, `example_agent.py`, `benchmarks.py`, `test_controller.py` (Python >= 3.10 stdlib only)

---

## 1. Problem Formulation

Consider a discrete-time sequential decision agent executing over horizon `t = 0, ..., T-1` with a finite resource envelope `B_0 > 0` (compute, tokens, or energy). Executing an action costs `c_act > 0` and yields reward `g_t > 0` if safe, or incurs an asymmetric Type-II utility penalty `C_II >> C_I` plus a remediation budget loss `b_crash > 0` on critical failure. Abstaining or halting incurs a reversible Type-I penalty `C_I`.

The agent reads a cheap primary probe `s_prim,t in [0, 1]` (cost `c_probe`) and may invoke an expensive orthogonal verifier `s_orth,t in [0, 1]` (cost `c_orth >> c_probe`). Under finite `B_0`, three coupled failure modes arise: (1) over-monitoring drain from unconditional auditing, (2) drift absorption under sliding EWMA anchors, and (3) unbuffered budget depletion leaving zero safety margin for shutdown or handoff.

---

## 2. Three-Invariant Controller & Operating-Envelope Pre-Screen

`SobrietyController` enforces three composable invariants under strict non-negative budget accounting (`B_t >= 0`):

1. **Alert-Aware Lazy Reflexive Gating:** when `use_orthogonal_verifier=True` and `lazy_gating=True`, `s_orth` is invoked in nominal mode iff `s_prim > trigger_sp`, `S_t > 0.65 * h`, or on heartbeat (`t mod H == 0`, `H = 6`). During active alert, audits are suppressed while `s_prim > trigger_sp` and triggered only on heartbeat or when `s_prim <= trigger_sp` to confirm recovery. Fused signal: `z_t = (1 - w) * s_prim + w * s_orth` (`w = 0.70`) when audited, else `z_t = s_prim`.
2. **Bounded Fixed-Anchor CUSUM (Anti-Windup) + 2-Step Hysteresis:** given a fixed anchor `mu_ref` calibrated strictly on a held-out calibration split, `S_t = min(cusum_max, max(0, S_{t-1} + z_t - mu_ref))` (default `cusum_max = cusum_hi`, with decay `0.08` on abstention). Alert engages if `S_t >= cusum_hi` or `z_t >= mu_ref + sig_hi_delta` and clears after `hyst_steps = 2` consecutive calm steps (`S_t <= 0.45 * cusum_hi` and `z_t < mu_ref - sig_lo_delta`). Capping `S_t` prevents integrator windup during prolonged crises.
3. **Guaranteed Reserve Floor & Terminal `HALT`:** with `reserve_ratio > 0`, `decide()` halts cleanly (`Action.HALT`, `reliable=False`, zero subsequent spend until `reset()`) if an `ABSTAIN` step would cross `B_res = reserve_ratio * B_0` OR if an `ACT` step plus its worst-case declared remediation loss (`max_crash_budget_hit`) would cross `B_res`. Thus any bounded crash (`b_crash <= max_crash_budget_hit`) mathematically preserves `B_res`. If an unmodeled crash exceeds `max_crash_budget_hit`, `record_outcome()` records the true loss, flags `reserve_breached = True`, and halts.

### Operating-Envelope Pre-Screen & Calibration Utilities
`screen_operating_envelope(auroc_prim, error_corr, has_temporal_drift)` evaluates calibration-split diagnostics and exposes `.controller_flags()` (`use_orthogonal_verifier`, `lazy_gating`, `use_temporal_cusum`):
* `error_corr >= 0.50` -> disables external orthogonal auditing (`use_orthogonal_verifier=False`, `lazy_gating_allowed=False`).
* `auroc_prim < 0.70` and `error_corr < 0.50` -> enables full orthogonal auditing (`use_orthogonal_verifier=True`, `lazy_gating_allowed=False`).
* `not has_temporal_drift` -> disables CUSUM/hysteresis (`use_temporal_cusum=False`).
`llm_risk_signals()` and `calibrate_controller()` expose black-box signal extraction and automated calibration directly in `sobriety_controller.py`.

---

## 3. Experimental Protocol & Verification

All results reproduce via `python benchmarks.py --suite all --data-dir ./data` and 13 automated unit tests (`python -m unittest discover -v`), including adversarial tests for reserve preservation under crashes/abstention, CUSUM anti-windup after 30 high-risk steps, end-to-end correlated-verifier shutdown, and zero future leakage via future-mutation tests. Every suite compares policies at **equal reserve levels** (0% vs. 0% and 20% vs. 20%, with `B1_With_Reserve_20` and `B4_With_Reserve_20`), with bounded CUSUM parity and 0 reserve breaches globally.

---

## 4. Out-of-Sample Quantitative Results (v3)

### 4.1 Suite 1: Stratified Synthetic Benchmark (200 unseen episodes)
Budget `95.0`, `C_I = 0.25`, `C_II = 18.0`, `b_crash = 4.0`.
* **0% reserve:** `Abl_No_Reserve_80_20` ranks #1 (`110.35`, `0.04%` err, `100.0%` safe) vs. `B1` (`102.09`, `1.26%` err, `85.0%` safe), `B4` (`87.01`, `2.75%` err, `57.0%` safe), `B0` (`86.28`, `53.5%` safe).
* **20% reserve (100% preserved):** `3_Invariants_Full` ranks #1 (`88.58`, `Std 15.56`, `0.04%` err, `24.8%` aud, `100.0%` safe) ahead of `Abl_No_Lazy_Gating` (`85.46`, `75.6%` aud), `B1_With_Reserve_20` (`85.33`, `1.09%` err, `90.5%` safe), `B4_With_Reserve_20` (`82.48`, `1.09%` err, `54.6%` aud), and `Abl_EWMA_Anchor` (`82.19`, `1.44%` err).

### 4.2 Suite 2: Real Multi-Scale Series (FRED, 40% Cal / 60% OOS)
Strictly lagged `t-1 -> t` features on static revised FRED CSVs (not ALFRED real-time vintages):
* **R3 Financial Weekly (`T = 1,125`):** `Abl_No_Reserve_80_20` ranks #1 at 0% (`+371.6` vs. `B1` `+300.5`, `B4` `+278.9`). At 20% reserve, `3_Invariants_Full` ranks #1 (`+264.1`, `3.64%` err, `24.2%` aud) ahead of `Abl_No_Lazy_Gating` (`+259.0`, `67.5%` aud), `B1_With_Reserve_20` (`+182.7`), and `B4_With_Reserve_20` (`+128.2`).
* **R2 Industrial Monthly (`T = 503`):** `B4` (`+371.4`), `B1_With_Reserve_20` (`+341.1`), `B1` (`+323.7`), and `B4_With_Reserve_20` (`+322.9`) outperform `3_Invariants_Full` (`+289.8`, `1.37%` err, `23.3%` aud). Lazy gating still outperforms `Abl_No_Lazy_Gating` (`+283.2`, `74.0%` aud) and `B0` (`+214.3`).
* **R1 Macro Quarterly (`T = 180`, boundary case):** `B1` (`+98.3`), `B1_With_Reserve_20` (`+90.1`), and `Abl_EWMA_Anchor` (`+82.3`) outperform `3_Invariants_Full` (`+24.9`) due to a noisy orthogonal inflation proxy and a calmer OOS regime than calibration.

### 4.3 Suite 3: Real Frontier LLM Traces + Verifier Cost Sensitivity (Atlas v2)
Disjoint 40/60 MMLU pools, 36 non-stationary OOS episodes (`g = 1.50`, `C_II = 8.0`, `b_crash = 2.5`):
* **`gpt-5.4-nano` (AUROC `0.582`) -> `claude-opus-4-5` (`rho = +0.198`) / `gemini-3.1-pro` (`rho = +0.177`):** pre-screen flags `USE_FULL_ORTHOGONAL_AUDIT`. At `c_orth = 0.08`, continuous auditing (`B4` `+92.7/+92.6`, `B4_Res` `+64.6/+66.6`, `Abl_No_Lazy` `+48.0/+50.6`) cuts error rates from `~30%` to `~4.3%`, whereas lazy gating fails (`-54.3/-62.3`). At realistic frontier verifier costs (`c_orth = 0.50` / `1.00`), `B4` drops to `+48.7/+23.8` (`Opus`) and `+53.0/+28.0` (`Gemini`), while `Abl_No_Lazy` drops to `-0.3/+2.5` (`Ovh%` up to `210.5%`).
* **`claude-opus-4-5` (AUROC `0.798`) -> `gemini-3.1-pro` (`rho = +0.599`):** pre-screen disables external LLM auditing (`VERIFIER_CORRELATED`). Primary thresholding (`B1` `+132.0`, `B1_With_Reserve_20` `+99.7`) and even `B0` (`+107.7`) beat `3_Invariants_Full` (`+88.9`). When auditing is forced at `c_orth = 1.00`, lazy gating degrades far less (`+51.4`) than continuous auditing (`Abl_No_Lazy` `+26.2`, `B4_Res` `+26.8`).

---

## 5. Limits & Provenance

1. Hard reserve protection holds for bounded crashes (`b_crash <= max_crash_budget_hit`).
2. FRED CSVs are static revised series without real-time publication lag modeling; synthetic `s_orth` is a low-noise verifier; Suite 3 replays offline single-turn LLM items.
3. **Provenance:** FRED (Federal Reserve Bank of St. Louis) and Cacioli (2026), *The Metacognitive Profile Atlas*, arXiv:2605.06673v2 (CC BY 4.0).
