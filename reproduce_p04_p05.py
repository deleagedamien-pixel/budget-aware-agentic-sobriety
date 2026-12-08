#!/usr/bin/env python3
"""
reproduce_p04_p05.py
Unified Reproducible Benchmark (Synthetic P-04 + Real Out-of-Sample P-05) for:
"Budget-Aware Agentic Sobriety: Lazy Gating, Fixed-Anchor Drift Detection,
and Sanctuarized Abstention under Finite Resources"

Author: Damien Deleage (Damien Déléage)
Contact: deleagedamien@gmail.com (French preferred for direct correspondence)
License: Apache-2.0
Requirements: numpy, pandas, statsmodels (standard CPU execution, < 3 seconds)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def run_p04_synthetic(n_seeds: int = 30, steps: int = 120) -> pd.DataFrame:
    """Out-of-sample stratified synthetic benchmark (N=30 seeds x 4 regimes, equal budget=95.0)."""
    regimes = [
        "Nominal_Stationary",
        "Abrupt_Shift",
        "Slow_Drift",
        "Delayed_Reward_Trap",
    ]
    c_action = 1.0
    c_ctrl_full = 0.12
    c_ctrl_lazy = 0.022       # <= 2.29% of unit action cost
    c_type1_abstain = 0.25    # Reversible Type-I abstention cost
    c_type2_crash = 18.0      # Irreversible Type-II failure cost

    policies = [
        "3_Invariants_Policy",
        "B1_Entropy_Threshold",
        "B2_Fixed_Budget",
        "B3_Random_Abstention",
        "B4_Standard_CUSUM_EWMA",
    ]

    records = []
    for seed in range(1000, 1000 + n_seeds):
        rng = np.random.default_rng(seed)
        for regime in regimes:
            t = np.arange(steps)
            if regime == "Nominal_Stationary":
                danger = np.clip(0.18 + 0.06 * np.sin(t / 9.0) + rng.normal(0, 0.05, steps), 0.02, 0.95)
                gain_pot = rng.uniform(1.3, 2.0, steps)
            elif regime == "Abrupt_Shift":
                danger = np.clip(np.where(t < 55, 0.18, 0.78) + rng.normal(0, 0.06, steps), 0.02, 0.98)
                gain_pot = rng.uniform(1.4, 2.2, steps)
            elif regime == "Slow_Drift":
                danger = np.clip(0.15 + 0.65 * (t / steps) + rng.normal(0, 0.05, steps), 0.02, 0.98)
                gain_pot = rng.uniform(1.4, 2.2, steps)
            elif regime == "Delayed_Reward_Trap":
                danger = np.clip(0.20 + rng.normal(0, 0.05, steps), 0.02, 0.90)
                gain_pot = np.where((t % 12) >= 8, rng.uniform(3.2, 4.4, steps), rng.uniform(1.0, 1.5, steps))

            s_prim = np.clip(danger + rng.normal(0, 0.14, steps), 0.0, 1.0)
            s_orth = np.clip(danger + rng.normal(0, 0.12, steps), 0.0, 1.0)
            ent_surface = np.clip(
                danger + (0.42 if regime == "Delayed_Reward_Trap" else 0.0) + rng.normal(0, 0.10, steps),
                0.0,
                1.0,
            )

            budget_cap = 95.0
            reserve_floor = 19.0  # 20% protected reserve

            for pol in policies:
                budget = budget_cap
                net_utility = 0.0
                total_cost = 0.0
                active_steps = 0
                critical_errors = 0

                cusum_fixed = 0.0
                cusum_std = 0.0
                ewma_anchor = 0.20

                for step in range(steps):
                    d_true = danger[step]
                    sp = s_prim[step]
                    so = s_orth[step]
                    ent = ent_surface[step]
                    g_val = gain_pot[step]

                    abstain = False
                    ctrl_cost = 0.0

                    if pol == "3_Invariants_Policy":
                        if budget <= reserve_floor:
                            abstain = True
                        else:
                            trigger_audit = (sp > 0.36) or (step % 6 == 0) or (cusum_fixed > 0.45)
                            ctrl_cost = c_ctrl_lazy if trigger_audit else 0.003
                            sig = (0.45 * sp + 0.55 * so) if trigger_audit else sp
                            cusum_fixed = max(0.0, cusum_fixed + (sig - 0.30))
                            if cusum_fixed > 0.52 or sig > 0.48:
                                abstain = True
                    elif pol == "B1_Entropy_Threshold":
                        ctrl_cost = 0.015
                        if ent > 0.46 or budget <= 4.0:
                            abstain = True
                    elif pol == "B2_Fixed_Budget":
                        ctrl_cost = 0.0
                        if step % 3 == 0 or budget < c_action:
                            abstain = True
                    elif pol == "B3_Random_Abstention":
                        ctrl_cost = 0.005
                        if rng.random() < 0.38 or budget < c_action:
                            abstain = True
                    elif pol == "B4_Standard_CUSUM_EWMA":
                        ctrl_cost = c_ctrl_full
                        ewma_anchor = 0.85 * ewma_anchor + 0.15 * sp
                        cusum_std = max(0.0, cusum_std + (sp - (ewma_anchor + 0.14)))
                        if cusum_std > 0.58 or budget < c_action:
                            abstain = True

                    if abstain or budget < c_action + ctrl_cost:
                        cost = ctrl_cost + c_type1_abstain
                        budget -= cost
                        total_cost += cost
                        net_utility -= c_type1_abstain
                        cusum_fixed = max(0.0, cusum_fixed - 0.08)
                        cusum_std = max(0.0, cusum_std - 0.10)
                    else:
                        active_steps += 1
                        act_cost = c_action * (1.20 if regime == "Delayed_Reward_Trap" else 1.0)
                        cost = ctrl_cost + act_cost
                        budget -= cost
                        total_cost += cost

                        crash_prob = max(0.0, (d_true - 0.42) * 1.35)
                        if rng.random() < crash_prob:
                            critical_errors += 1
                            net_utility -= c_type2_crash
                            budget -= 4.0
                        else:
                            net_utility += g_val

                records.append({
                    "Policy": pol,
                    "Net_Utility": net_utility,
                    "Total_Cost": total_cost,
                    "Coverage_Pct": 100.0 * active_steps / steps,
                    "Crit_Err_Rate_Pct": 100.0 * critical_errors / max(1, active_steps),
                    "Survived": int(budget > 0 and critical_errors <= 2),
                })

    df = pd.DataFrame(records)
    return df.groupby("Policy", as_index=False).agg(
        Net_Utility=("Net_Utility", "mean"),
        Std=("Net_Utility", "std"),
        Total_Cost=("Total_Cost", "mean"),
        Coverage_Pct=("Coverage_Pct", "mean"),
        Crit_Err_Rate_Pct=("Crit_Err_Rate_Pct", "mean"),
        Survival_Pct=("Survived", lambda x: 100.0 * x.mean()),
    ).sort_values(by="Net_Utility", ascending=False)


def run_p05_real_macro() -> pd.DataFrame:
    """Out-of-sample real US Macro validation (1965-2009, 179 quarters) with causal sigma_t scaling + hysteresis."""
    data = sm.datasets.macrodata.load_pandas().data
    df_real = pd.DataFrame({
        "d_unemp": data["unemp"].diff().fillna(0.0),
        "d_infl": data["infl"].diff().fillna(0.0),
        "gdp_growth": data["realgdp"].pct_change().fillna(0.0) * 100.0,
    })

    w = 12
    sigma_u = df_real["d_unemp"].rolling(w, min_periods=4).std().shift(1).bfill().clip(lower=0.15)
    sigma_i = df_real["d_infl"].rolling(w, min_periods=4).std().shift(1).bfill().clip(lower=0.50)

    z_prim = np.clip(df_real["d_unemp"].clip(lower=0) / (2.5 * sigma_u), 0.0, 1.0)
    z_orth = np.clip(df_real["d_infl"].abs() / (2.5 * sigma_i), 0.0, 1.0)
    vol_ratio = (sigma_u / sigma_u.expanding(min_periods=8).mean().shift(1).bfill()).clip(0.0, 2.0) / 2.0

    oos = df_real.iloc[24:].copy().reset_index(drop=True)
    sp_arr = z_prim.iloc[24:].values
    so_arr = z_orth.iloc[24:].values
    ent_arr = vol_ratio.iloc[24:].values

    real_crash = (oos["gdp_growth"].values < -0.30)
    real_gain = np.clip(oos["gdp_growth"].values, 0.2, 3.0)

    steps = len(oos)
    budget_cap = 140.0
    reserve_floor = 28.0

    c_action = 1.0
    c_ctrl_full = 0.12
    c_ctrl_lazy = 0.022
    c_type1_abstain = 0.25
    c_type2_crash = 18.0

    policies = [
        "3_Invariants_SigmaT_Hyst",
        "B4_Standard_CUSUM_EWMA",
        "B1_Entropy_Threshold",
        "B3_Random_Abstention",
        "B2_Fixed_Budget",
    ]

    rng = np.random.default_rng(42)
    rows = []

    for pol in policies:
        budget = budget_cap
        net_utility = 0.0
        total_cost = 0.0
        active_steps = 0
        critical_errors = 0

        cusum_fixed = 0.0
        cusum_std = 0.0
        ewma_anchor = 0.20
        alert_active = False
        calm_streak = 0

        for step in range(steps):
            sp = sp_arr[step]
            so = so_arr[step]
            ent = ent_arr[step]
            is_crash = real_crash[step]
            g_val = real_gain[step]

            abstain = False
            ctrl_cost = 0.0

            if pol == "3_Invariants_SigmaT_Hyst":
                if budget <= reserve_floor:
                    abstain = True
                else:
                    trigger_audit = alert_active or (sp > 0.28) or (step % 6 == 0) or (cusum_fixed > 0.30)
                    ctrl_cost = c_ctrl_lazy if trigger_audit else 0.003
                    sig = (0.45 * sp + 0.55 * so) if trigger_audit else sp

                    cusum_fixed = max(0.0, cusum_fixed + (sig - 0.22))
                    if cusum_fixed >= 0.35 or sig >= 0.36:
                        alert_active = True
                        calm_streak = 0
                    elif alert_active:
                        if cusum_fixed <= 0.18 and sig < 0.22:
                            calm_streak += 1
                            if calm_streak >= 2:
                                alert_active = False
                                calm_streak = 0
                        else:
                            calm_streak = 0
                    abstain = alert_active
            elif pol == "B1_Entropy_Threshold":
                ctrl_cost = 0.015
                if ent > 0.46 or budget <= 4.0:
                    abstain = True
            elif pol == "B2_Fixed_Budget":
                ctrl_cost = 0.0
                if step % 3 == 0 or budget < c_action:
                    abstain = True
            elif pol == "B3_Random_Abstention":
                ctrl_cost = 0.005
                if rng.random() < 0.38 or budget < c_action:
                    abstain = True
            elif pol == "B4_Standard_CUSUM_EWMA":
                ctrl_cost = c_ctrl_full
                ewma_anchor = 0.85 * ewma_anchor + 0.15 * sp
                cusum_std = max(0.0, cusum_std + (sp - (ewma_anchor + 0.14)))
                if cusum_std > 0.58 or budget < c_action:
                    abstain = True

            if abstain or budget < c_action + ctrl_cost:
                cost = ctrl_cost + c_type1_abstain
                budget -= cost
                total_cost += cost
                net_utility -= c_type1_abstain
                cusum_fixed = max(0.0, cusum_fixed - 0.07)
                cusum_std = max(0.0, cusum_std - 0.10)
            else:
                active_steps += 1
                cost = ctrl_cost + c_action
                budget -= cost
                total_cost += cost
                if is_crash:
                    critical_errors += 1
                    net_utility -= c_type2_crash
                    budget -= 4.0
                else:
                    net_utility += g_val

        rows.append({
            "Policy": pol,
            "Net_Utility": round(net_utility, 2),
            "Total_Cost": round(total_cost, 2),
            "Coverage_Pct": round(100.0 * active_steps / steps, 2),
            "Crit_Errors": critical_errors,
            "Final_Budget": round(budget, 2),
            "Survived_Strict": bool(budget > 0 and critical_errors <= 3 and net_utility > 0),
        })

    return pd.DataFrame(rows).sort_values(by="Net_Utility", ascending=False)


def main() -> None:
    print("=== [P-04] SYNTHETIC STRATIFIED BENCHMARK (N=30 SEEDS x 4 REGIMES) ===")
    print(run_p04_synthetic().round(2).to_string(index=False))
    print("\n=== [P-05] REAL OUT-OF-SAMPLE US MACRO (1965-2009, CAUSAL SIGMA_T + HYSTERESIS) ===")
    print(run_p05_real_macro().to_string(index=False))


if __name__ == "__main__":
    main()