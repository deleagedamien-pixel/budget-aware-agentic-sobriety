# Full Benchmark Results (v3)

> Version française : [BENCHMARKS_FR.md](BENCHMARKS_FR.md) | Back to [README.md](README.md)

All results below are reproduced identically offline with:

```bash
python benchmarks.py --suite all --data-dir ./data
```

### Fairness Controls & Metric Definitions
* **Equal sensor pricing:** every policy pays `c_cheap_probe = 0.003` and `c_orth_audit = 0.08` (except in the Suite 3 verifier-cost sensitivity sweep at `0.50` and `1.00`).
* **Reserve parity:** every suite evaluates both **0%-reserve** policies (`Abl_No_Reserve_80_20`, `B1_Calibrated_Primary_Thresh`, `B4_Fair_Full_CUSUM_EWMA`, `B0_Always_Act`, `B2_Fixed_Duty_Cycle`, `B3_Random_Abstention`) and **20%-reserve** policies (`3_Invariants_Full`, `Abl_No_Lazy_Gating`, `Abl_EWMA_Anchor`, `B1_With_Reserve_20`, `B4_With_Reserve_20`). All 20%-reserve policies provision `crash_budget_hit` before `ACT` and protect `reserve_floor` on `ABSTAIN`, achieving **0 reserve breaches** globally.
* **Bounded CUSUM parity:** anti-windup capping (`cusum_max = h`) is applied consistently to both `3_Invariants_Full` and all CUSUM baselines (`B4_*`, `Abl_EWMA_Anchor`).
* **Metrics:** `Util` = mean net utility; `Cov%` = fraction of steps executing `ACT`; `Err` = mean critical errors per episode; `Err%` = `100 * Crit_Err / Active_Steps`; `Ovh%` = `100 * Ctrl_Cost / Action_Cost`; `Aud%` = fraction of steps invoking `s_orth`; `Safe%` = fraction of episodes with `<= 2` critical errors and no bankruptcy; `Res%` = fraction of episodes ending with `Final_Budget >= reserve_floor`.

---

## Suite 1 — Stratified Synthetic Benchmark (50 unseen seeds x 4 regimes = 200 episodes)

Regimes: `Nominal_Stationary`, `Abrupt_Shift`, `Slow_Drift`, `Delayed_Reward_Trap`. Budget `95.0`, `C_I = 0.25`, `C_II = 18.0`, `crash_budget_hit = 4.0`. Calibrated strictly on seeds `0..14`: `3I=(0.36, 0.60)`, `B1=0.50/res=0.50`, `B4=(0.05, 0.12, 0.60)/res=(0.05, 0.12, 0.60)`. *Note: `s_orth` is latent risk + Gaussian noise (`std=0.10`), representing a strong low-noise verifier.*

| Policy | Reserve | Util | Std | Cov% | Err | Err% | Ovh% | Aud% | Budg | Safe% | Res% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Abl_No_Reserve_80_20`** | 0% | **110.35** | 35.75 | 56.7 | **0.03** | **0.04** | 4.12 | 28.7 | 20.2 | **100.0** | 50.0 |
| `B1_Calibrated_Primary_Thresh` | 0% | 102.09 | 49.22 | 60.3 | 0.91 | 1.26 | 0.45 | 0.0 | 15.0 | 85.0 | 38.0 |
| **`3_Invariants_Full`** | **20%** | **88.58** | **15.56** | 48.1 | **0.03** | **0.04** | **4.23** | **24.8** | **31.7** | **100.0** | **100.0** |
| `B4_Fair_Full_CUSUM_EWMA` | 0% | 87.01 | 61.19 | 63.7 | 2.10 | 2.75 | 8.12 | 67.8 | 0.5 | 57.0 | 0.0 |
| `B0_Always_Act` | 0% | 86.28 | 74.04 | 67.7 | 2.59 | 3.19 | 0.00 | 0.0 | 0.0 | 53.5 | 0.0 |
| `Abl_No_Lazy_Gating` | 20% | 85.46 | 13.42 | 47.0 | 0.03 | 0.04 | 12.27 | 75.6 | 28.5 | 100.0 | 100.0 |
| `B1_With_Reserve_20` | 20% | 85.33 | 25.55 | 51.8 | 0.68 | 1.09 | 0.45 | 0.0 | 26.9 | 90.5 | 100.0 |
| `B4_With_Reserve_20` | 20% | 82.48 | 19.87 | 51.0 | 0.67 | 1.09 | 8.18 | 54.6 | 23.1 | 99.0 | 100.0 |
| `Abl_EWMA_Anchor` | 20% | 82.19 | 27.25 | 52.7 | 0.91 | 1.44 | 3.40 | 22.1 | 23.0 | 83.0 | 100.0 |
| `B2_Fixed_Duty_Cycle` | 0% | 37.26 | 111.68 | 59.4 | 4.21 | 5.92 | 0.00 | 0.0 | 3.8 | 50.0 | 0.0 |
| `B3_Random_Abstention` | 0% | 20.21 | 112.06 | 55.4 | 4.50 | 6.77 | 0.00 | 0.0 | 7.7 | 50.0 | 19.0 |

`Min Final_Budget = 0.0000` | `Reserve floor breaches = 0`.

---

## Suite 2 — Real Multi-Scale Economic & Financial Series (FRED, 40% Cal / 60% OOS)

*Methodological caveat:* Features use strictly lagged `t-1 -> t` observables and causal scale normalizers (zero `.bfill()`, verified by future-mutation unit test), but the bundled FRED CSVs contain static final revised values rather than real-time ALFRED vintages and publication delays. `B3` is averaged over `N = 200` seeds.

### R1 — US Macro Quarterly (`GDPC1` + `UNRATE` + `CPIAUCSL`, OOS 1981-Q4..2026-Q3, `T = 180`)

| Policy | Util | Cov% | Err | Err% | Ovh% | Aud% | Bdg% | Res% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_Calibrated_Primary_Thresh` | **98.3** | 68.3 | 5.0 | 4.07 | 0.40 | 0.0 | 0.4 | 0.0 |
| `B1_With_Reserve_20` | **90.1** | 54.4 | 3.0 | 3.06 | 0.41 | 0.0 | 23.3 | 100.0 |
| `Abl_EWMA_Anchor` | 82.3 | 52.8 | 3.0 | 3.16 | 3.73 | 22.8 | 23.2 | 100.0 |
| `B4_Fair_Full_CUSUM_EWMA` | 57.2 | 62.2 | 6.0 | 5.36 | 9.29 | 72.2 | 0.0 | 0.0 |
| `B4_With_Reserve_20` | 47.6 | 47.2 | 4.0 | 4.71 | 10.82 | 63.9 | 23.5 | 100.0 |
| `Abl_No_Lazy_Gating` | 35.7 | 46.1 | 4.0 | 4.82 | 13.98 | 80.6 | 23.2 | 100.0 |
| `Abl_No_Reserve_80_20` | 35.5 | 63.3 | 7.0 | 6.14 | 3.99 | 29.4 | 0.0 | 0.0 |
| `3_Invariants_Full` | 24.9 | 48.3 | 5.0 | 5.75 | 4.77 | 27.2 | 22.8 | 100.0 |
| `B2_Fixed_Duty_Cycle` | 18.0 | 62.2 | 8.0 | 7.14 | 0.00 | 0.0 | 0.0 | 0.0 |
| `B0_Always_Act` | -5.8 | 60.0 | 9.0 | 8.33 | 0.00 | 0.0 | 0.0 | 0.0 |
| `B3_Random_Abst (N=200)` | -14.5 | 57.7 | 8.7 | 8.39 | 0.00 | 0.0 | 3.8 | 0.5 |

### R2 — US Industrial Monthly (`INDPRO` + `UNRATE` + `FEDFUNDS`, OOS 1984-12..2026-11, `T = 503`)

| Policy | Util | Cov% | Err | Err% | Ovh% | Aud% | Bdg% | Res% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B4_Fair_Full_CUSUM_EWMA` | **371.4** | 69.8 | 5.0 | 1.42 | 9.55 | 83.3 | 0.0 | 0.0 |
| `B1_With_Reserve_20` | **341.1** | 60.4 | 3.0 | 0.99 | 0.35 | 0.0 | 21.2 | 100.0 |
| `B1_Calibrated_Primary_Thresh` | 323.7 | 72.6 | 9.0 | 2.47 | 0.37 | 0.0 | 0.0 | 0.0 |
| `B4_With_Reserve_20` | 322.9 | 56.1 | 2.0 | 0.71 | 9.79 | 68.6 | 21.1 | 100.0 |
| `Abl_No_Reserve_80_20` | 293.6 | 70.4 | 9.0 | 2.54 | 3.55 | 29.0 | 0.0 | 0.0 |
| `Abl_EWMA_Anchor` | 290.0 | 57.9 | 4.0 | 1.37 | 3.48 | 23.3 | 21.2 | 100.0 |
| `3_Invariants_Full` | 289.8 | 57.9 | 4.0 | 1.37 | 3.48 | 23.3 | 21.2 | 100.0 |
| `Abl_No_Lazy_Gating` | 283.2 | 54.9 | 3.0 | 1.09 | 10.78 | 74.0 | 21.0 | 100.0 |
| `B0_Always_Act` | 214.3 | 69.6 | 13.0 | 3.71 | 0.00 | 0.0 | 0.1 | 0.0 |
| `B2_Fixed_Duty_Cycle` | 161.4 | 66.6 | 14.0 | 4.18 | 0.00 | 0.0 | 2.8 | 0.0 |
| `B3_Random_Abst (N=200)` | 95.5 | 60.0 | 14.5 | 4.82 | 0.00 | 0.0 | 10.6 | 1.0 |

### R3 — Financial Weekly (`NASDAQCOM` + `VIXCLS`, OOS 2005-06-10..2026-12-22, `T = 1,125`)

| Policy | Util | Cov% | Err | Err% | Ovh% | Aud% | Bdg% | Res% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Abl_No_Reserve_80_20`** | **371.6** | 66.9 | 29.0 | 3.85 | 3.99 | 31.0 | 0.1 | 0.0 |
| `B1_Calibrated_Primary_Thresh` | 300.5 | 67.6 | 34.0 | 4.47 | 0.31 | 0.0 | 0.1 | 0.0 |
| `B4_Fair_Full_CUSUM_EWMA` | 278.9 | 63.6 | 31.0 | 4.34 | 8.41 | 66.8 | 0.1 | 0.0 |
| **`3_Invariants_Full`** | **264.1** | 53.7 | **22.0** | **3.64** | **3.88** | **24.2** | **20.5** | **100.0** |
| `Abl_No_Lazy_Gating` | 259.0 | 51.1 | 20.0 | 3.48 | 10.56 | 67.5 | 20.5 | 100.0 |
| `B1_With_Reserve_20` | 182.7 | 53.9 | 27.0 | 4.46 | 0.31 | 0.0 | 20.5 | 100.0 |
| `Abl_EWMA_Anchor` | 182.4 | 53.0 | 26.0 | 4.36 | 2.55 | 15.3 | 20.5 | 100.0 |
| `B0_Always_Act` | 178.1 | 66.1 | 39.0 | 5.24 | 0.00 | 0.0 | 0.0 | 0.0 |
| `B2_Fixed_Duty_Cycle` | 158.1 | 65.8 | 40.0 | 5.41 | 0.00 | 0.0 | 0.0 | 0.0 |
| `B4_With_Reserve_20` | 128.2 | 50.0 | 26.0 | 4.62 | 8.57 | 53.6 | 20.5 | 100.0 |
| `B3_Random_Abst (N=200)` | 99.0 | 60.0 | 37.6 | 5.57 | 0.00 | 0.0 | 8.3 | 0.0 |

`Min Final_Budget = 0.0000` | `Reserve floor breaches = 0`.

---

## Suite 3 — Real Frontier LLM Traces + Verifier Cost Sensitivity (Atlas v2)

36 non-stationary OOS episodes (`In_Domain_Calm`, `Abrupt_OOD_Shift`, `Gradual_Domain_Drift`), disjoint 40/60 MMLU item pools, `g = 1.50`, `C_II = 8.0`, `crash_budget_hit = 2.5`, risk signals computed via `llm_risk_signals()`.

### Pair 1: `openai/gpt-5.4-nano` (`AUROC = 0.582`) -> `anthropic/claude-opus-4-5` (`rho = +0.198`)
*Pre-screen verdict:* `USE_FULL_ORTHOGONAL_AUDIT` (primary probe too weak for lazy gating).

| Policy (`c_orth = 0.08`) | Util | Cov% | Err% | Ovh% | Aud% | Res% | Util @ `c_orth=0.50` *(Aud%/Ovh%)* | Util @ `c_orth=1.00` *(Aud%/Ovh%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B4_Fair_Full_CUSUM_EWMA` | **92.7** | 64.4 | 4.23 | 11.72 | 94.3 | 0.0 | **48.7** *(62.2 / 71.2)* | **23.8** *(44.1 / 139.2)* |
| `B4_With_Reserve_20` | **64.6** | 50.7 | 4.31 | 11.54 | 73.2 | 100.0 | **29.3** *(47.7 / 69.6)* | **11.7** *(34.3 / 138.5)* |
| `Abl_No_Lazy_Gating` | 48.0 | 42.9 | 4.45 | 18.21 | 97.7 | 100.0 | 17.5 *(61.9 / 109.3)* | -0.3 *(40.9 / 210.5)* |
| `Abl_EWMA_Anchor` | -49.1 | 39.6 | 20.48 | 6.12 | 29.2 | 100.0 | — | — |
| `3_Invariants_Full` | -54.3 | 39.0 | 21.44 | 5.99 | 28.2 | 100.0 | -50.8 *(23.2 / 35.2)* | -49.3 *(19.2 / 68.6)* |
| `B1_With_Reserve_20` | -64.4 | 22.2 | 26.92 | 1.35 | 0.0 | 100.0 | -64.4 *(0.0 / 1.4)* | -64.4 *(0.0 / 1.4)* |
| `B1_Calibrated_Primary_Thresh` | -64.4 | 22.2 | 26.92 | 1.35 | 0.0 | 100.0 | -64.4 *(0.0 / 1.4)* | -64.4 *(0.0 / 1.4)* |
| `Abl_No_Reserve_80_20` | -66.9 | 49.1 | 22.62 | 6.08 | 36.0 | 0.0 | -58.5 *(29.9 / 35.8)* | -53.7 *(24.5 / 68.3)* |
| `B0_Always_Act` | -115.2 | 45.7 | 30.36 | 0.00 | 0.0 | 0.0 | -115.2 *(0.0 / 0.0)* | -115.2 *(0.0 / 0.0)* |
| `B2_Fixed_Duty_Cycle` | -120.3 | 45.1 | 31.30 | 0.00 | 0.0 | 0.0 | — | — |
| `B3_Random_Abstention` | -127.9 | 44.1 | 32.80 | 0.00 | 0.0 | 0.0 | — | — |

### Pair 2: `openai/gpt-5.4-nano` (`AUROC = 0.582`) -> `google/gemini-3.1-pro` (`rho = +0.177`)
*Pre-screen verdict:* `USE_FULL_ORTHOGONAL_AUDIT`.

| Policy (`c_orth = 0.08`) | Util | Cov% | Err% | Ovh% | Aud% | Res% | Util @ `c_orth=0.50` *(Aud%/Ovh%)* | Util @ `c_orth=1.00` *(Aud%/Ovh%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B4_Fair_Full_CUSUM_EWMA` | **92.6** | 64.7 | 4.32 | 11.71 | 94.8 | 0.0 | **53.0** *(62.2 / 70.3)* | **28.0** *(44.2 / 137.8)* |
| `B4_With_Reserve_20` | **66.6** | 51.0 | 4.10 | 11.50 | 73.3 | 100.0 | **32.3** *(47.7 / 68.9)* | **13.9** *(34.5 / 138.5)* |
| `Abl_No_Lazy_Gating` | 50.6 | 45.1 | 4.72 | 17.10 | 96.4 | 100.0 | 20.2 *(58.1 / 97.7)* | 2.5 *(39.1 / 189.4)* |
| `B1_Calibrated_Primary_Thresh` | -37.6 | 20.6 | 18.45 | 1.46 | 0.0 | 100.0 | -37.6 *(0.0 / 1.5)* | -37.6 *(0.0 / 1.5)* |
| `B1_With_Reserve_20` | -51.7 | 40.9 | 20.85 | 0.52 | 0.0 | 100.0 | -51.7 *(0.0 / 0.5)* | -51.7 *(0.0 / 0.5)* |
| `Abl_EWMA_Anchor` | -60.4 | 38.8 | 22.56 | 4.58 | 21.1 | 100.0 | — | — |
| `3_Invariants_Full` | -62.3 | 38.8 | 22.91 | 4.33 | 19.9 | 100.0 | -58.0 *(17.4 / 25.7)* | -53.2 *(15.6 / 52.3)* |
| `Abl_No_Reserve_80_20` | -75.0 | 49.1 | 23.78 | 4.33 | 25.1 | 0.0 | -66.1 *(21.9 / 25.2)* | -60.2 *(19.5 / 51.1)* |
| `B0_Always_Act` | -108.6 | 46.5 | 29.15 | 0.00 | 0.0 | 0.0 | -108.6 *(0.0 / 0.0)* | -108.6 *(0.0 / 0.0)* |
| `B2_Fixed_Duty_Cycle` | -122.8 | 44.7 | 31.81 | 0.00 | 0.0 | 0.0 | — | — |
| `B3_Random_Abstention` | -123.9 | 44.6 | 32.00 | 0.00 | 0.0 | 0.0 | — | — |

### Pair 3: `anthropic/claude-opus-4-5` (`AUROC = 0.798`) -> `google/gemini-3.1-pro` (`rho = +0.599`)
*Pre-screen verdict:* `VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE` (`use_orthogonal_verifier=False`).

| Policy (`c_orth = 0.08`) | Util | Cov% | Err% | Ovh% | Aud% | Res% | Util @ `c_orth=0.50` *(Aud%/Ovh%)* | Util @ `c_orth=1.00` *(Aud%/Ovh%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_Calibrated_Primary_Thresh` | **132.0** | 74.8 | 2.52 | 0.34 | 0.0 | 0.0 | **132.0** *(0.0 / 0.3)* | **132.0** *(0.0 / 0.3)* |
| `Abl_No_Reserve_80_20` | 127.2 | 72.1 | 2.39 | 4.55 | 39.4 | 0.0 | 98.9 *(31.0 / 25.9)* | 76.7 *(24.9 / 49.1)* |
| `B4_Fair_Full_CUSUM_EWMA` | 120.3 | 69.6 | 2.50 | 8.29 | 72.1 | 0.0 | 72.4 *(51.6 / 51.4)* | 44.9 *(38.8 / 102.6)* |
| `B0_Always_Act` | 107.7 | 72.2 | 4.31 | 0.00 | 0.0 | 0.0 | 107.7 *(0.0 / 0.0)* | 107.7 *(0.0 / 0.0)* |
| `B1_With_Reserve_20` | **99.7** | 58.2 | **1.88** | 0.47 | 0.0 | 100.0 | **99.7** *(0.0 / 0.5)* | **99.7** *(0.0 / 0.5)* |
| `B2_Fixed_Duty_Cycle` | 94.3 | 66.5 | 4.51 | 0.00 | 0.0 | 0.0 | — | — |
| `B3_Random_Abstention` | 91.6 | 63.8 | 4.21 | 0.00 | 0.0 | 16.7 | — | — |
| `3_Invariants_Full` | 88.9 | 56.0 | 2.58 | 4.29 | 28.8 | 100.0 | 67.2 *(23.0 / 24.6)* | 51.4 *(19.3 / 48.7)* |
| `Abl_EWMA_Anchor` | 86.8 | 55.8 | 2.79 | 4.13 | 27.6 | 100.0 | — | — |
| `Abl_No_Lazy_Gating` | 82.8 | 53.8 | 2.72 | 8.53 | 57.3 | 100.0 | 47.8 *(41.1 / 53.1)* | 26.2 *(30.7 / 106.0)* |
| `B4_With_Reserve_20` | 80.8 | 53.6 | 2.94 | 8.24 | 55.2 | 100.0 | 47.1 *(40.0 / 51.3)* | 26.8 *(30.2 / 102.8)* |

`Min Final_Budget = 0.0000` | `Reserve floor breaches = 0`.
