# Budget-Aware Agentic Sobriety: Lazy Gating, Fixed-Anchor Drift Detection, and Sanctuarized Abstention under Finite Resources

**Author:** Damien Déléage  
**Contact:** `deleagedamien@gmail.com` *(French preferred for direct correspondence)*  
**License:** Apache-2.0

## Abstract

Autonomous LLM-based agents operating under finite compute, token, or energy budgets frequently fail due to three coupled pathologies: (i) continuous self-monitoring overhead that drains action capacity, (ii) sliding-window baselines (EWMA) that silently absorb slow distribution drift, and (iii) uncalibrated confidence under asymmetric failure costs.

This repository provides a minimal, self-contained three-invariant controller:

1. **Lazy Reflexive Gating:** Trigger orthogonal verification only on anomaly spikes or periodic heartbeats, capping controller overhead at $\le 2.29\%$ of unit action cost.
2. **Fixed-Anchor Change Detection:** Combine causal rolling scale normalization ($\sigma_t$) with a non-adaptive CUSUM reference and 2-step hysteresis, avoiding sliding-anchor drift blindness.
3. **Sanctuarized Abstention (`fiable=False`):** Enforce a strict 80/20 active-to-reserve budget split with explicit halting once the 20% safety floor is reached.

## Benchmark Summary (`P-04` & `P-05`)

Across an out-of-sample stratified synthetic benchmark ($N = 30$ seeds $\times$ 4 regimes, equal budget envelope = 95.0) and a 44-year non-stationary real macroeconomic series (US Macro 1965–2009, 179 quarters, zero future leakage), the three-invariant policy achieves **100% survival** on synthetic regimes ($0.01\%$ critical error rate, net utility $92.47 \pm 24.11$) and **positive net utility** ($+15.04$, 1 critical error, $+41.72$ final budget) on real shocks where standard CUSUM+EWMA and static entropy thresholding exhaust their budgets.

## Reproducibility

```bash
pip install numpy pandas statsmodels
python reproduce_p04_p05.py
