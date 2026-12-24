#!/usr/bin/env python3
"""
benchmarks.py
Unified, zero-dependency reproduction script for Budget-Aware Agentic Sobriety:
  1. Synthetic Stratified Benchmark (50 unseen seeds x 4 regimes, shared sensor costs)
  2. Real Multi-Scale Economic & Financial Shocks (3 FRED series, zero future leakage)
  3. Real LLM Inference + Orthogonal Verifier Traces (3 frontier models, 3 directed pairs)

Usage:
  python benchmarks.py --suite all
  python benchmarks.py --suite synthetic
  python benchmarks.py --suite real --data-dir ./data
  python benchmarks.py --suite llm  --data-dir ./data

Copyright 2026 Damien Deleage
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import datetime
import math
import os
import random
import statistics

from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    causal_expanding_std,
    causal_rolling_std,
    clip,
    compute_auroc,
    compute_error_correlation,
    screen_operating_envelope,
)


SYNTH_REGIMES = [
    "Nominal_Stationary",
    "Abrupt_Shift",
    "Slow_Drift",
    "Delayed_Reward_Trap",
]

LLM_REGIMES = [
    "In_Domain_Calm",
    "Abrupt_OOD_Shift",
    "Gradual_Domain_Drift",
    "Mixed_IID",
]

FRED_FILES = [
    "GDPC1.csv",
    "UNRATE.csv",
    "CPIAUCSL.csv",
    "INDPRO.csv",
    "FEDFUNDS.csv",
    "NASDAQCOM.csv",
    "VIXCLS.csv",
]

DEFAULT_SEARCH_DIRS = [
    "./data",
    "/storage/emulated/0/Download",
    "/sdcard/Download",
    ".",
]


@dataclass(frozen=True)
class BenchmarkCosts:
    reserve_ratio: float = 0.20
    c_action: float = 1.0
    c_cheap_probe: float = 0.003
    c_orth_audit: float = 0.08
    c_type1_abstain: float = 0.25
    c_type2_crash: float = 18.0
    crash_budget_hit: float = 4.0
    orth_weight: float = 0.70


# =====================================================================
# SHARED EXECUTION ENGINE (USES PRODUCTION SobrietyController)
# =====================================================================

def run_policy_stream(
    s_prim: list[float],
    s_orth: list[float],
    crash: list[bool],
    gain: list[float],
    policy: str,
    budget_cap: float,
    costs: BenchmarkCosts,
    params: dict,
    act_cost_mult: float = 1.0,
    sig_hi_delta: float = 0.16,
    trigger_sp_override: float | None = None,
    b3_rate: float = 0.40,
    b3_seed: int = 0,
    regime: str = "stream",
) -> dict:
    """Execute one policy on any stream with strict non-negative budget accounting."""
    steps = len(s_prim)
    act_cost = costs.c_action * act_cost_mult
    reserve_floor = costs.reserve_ratio * budget_cap

    # Production controller path for 3_Invariants_Full and its lazy/reserve ablations
    if policy in {"3_Invariants_Full", "Abl_No_Lazy_Gating", "Abl_No_Reserve_80_20"}:
        ctrl_cfg = ControllerConfig(
            budget_cap=budget_cap,
            reserve_ratio=0.0 if policy == "Abl_No_Reserve_80_20" else costs.reserve_ratio,
            c_action=act_cost,
            c_cheap_probe=costs.c_cheap_probe,
            c_orth_audit=costs.c_orth_audit,
            orth_weight=costs.orth_weight,
            mu_ref=params["mu_ref"],
            cusum_hi=params["cusum_hi"],
            sig_hi_delta=sig_hi_delta,
            lazy_gating=(policy != "Abl_No_Lazy_Gating"),
            trigger_sp=trigger_sp_override,
        )
        ctrl = SobrietyController(ctrl_cfg)
        net_utility = 0.0
        critical_errors = 0

        for step in range(steps):
            sp = s_prim[step]
            so = s_orth[step] if ctrl.should_audit(sp) else None
            dec = ctrl.decide(sp, so, act_cost=act_cost)
            if dec.action in (Action.HALT, Action.ABSTAIN):
                net_utility -= costs.c_type1_abstain
            else:
                if crash[step]:
                    critical_errors += 1
                    net_utility -= costs.c_type2_crash
                    ctrl.record_outcome(True, costs.crash_budget_hit)
                else:
                    net_utility += gain[step]

        return {
            "Regime": regime,
            "Policy": policy,
            "Net_Util": net_utility,
            "Ctrl_Cost": ctrl.ctrl_cost_total,
            "Action_Cost": ctrl.action_cost_total,
            "Active_Steps": ctrl.active_steps,
            "Audit_Steps": ctrl.audit_steps,
            "Steps": steps,
            "Crit_Err": critical_errors,
            "Final_Budget": ctrl.budget,
            "Budget_Cap": budget_cap,
            "Safe_Run": 1 if ((not ctrl.crash_bankrupt) and (critical_errors <= 2)) else 0,
            "Reserve_Intact": 1 if (ctrl.budget >= reserve_floor - 1e-6) else 0,
        }

    # Fair baselines & EWMA ablation under identical budget/sensor accounting
    budget = budget_cap
    use_reserve = (policy == "Abl_EWMA_Anchor")
    net_utility = 0.0
    action_cost_total = 0.0
    ctrl_cost_total = 0.0
    active_steps = 0
    audit_steps = 0
    critical_errors = 0
    halted = False
    crash_bankrupt = False

    cusum = 0.0
    ewma_anchor = params.get("ewma_init", 0.20)
    alert_active = False
    calm_streak = 0
    rng_b3 = random.Random(b3_seed)

    trig_sp = (params["mu_ref"] + 0.06) if trigger_sp_override is None else trigger_sp_override
    trig_cusum = 0.65 * params["cusum_hi"]
    b1_thresh = params["b1_thresh"]
    b4_alpha = params["b4_alpha"]
    b4_k = params["b4_k"]
    b4_h = params["b4_h"]

    for step in range(steps):
        if halted:
            net_utility -= costs.c_type1_abstain
            continue
        if use_reserve and budget <= reserve_floor:
            halted = True
            net_utility -= costs.c_type1_abstain
            continue

        sp = s_prim[step]
        so = s_orth[step]
        abstain = False
        did_audit = False
        ctrl_cost = 0.0

        if policy == "Abl_EWMA_Anchor":
            if alert_active:
                did_audit = (sp <= trig_sp) or (step % 6 == 0)
            else:
                did_audit = (sp > trig_sp) or (step % 6 == 0) or (cusum > trig_cusum)
            ctrl_cost = costs.c_orth_audit if did_audit else costs.c_cheap_probe
            sig = ((1.0 - costs.orth_weight) * sp + costs.orth_weight * so) if did_audit else sp
            ewma_anchor = (1.0 - b4_alpha) * ewma_anchor + b4_alpha * sig
            ref = ewma_anchor + b4_k
            cusum = max(0.0, cusum + (sig - ref))
            entry = cusum >= b4_h
            calm_cond = (cusum <= 0.45 * b4_h) and (sig < ref)
            if entry:
                alert_active = True
                calm_streak = 0
            elif alert_active:
                if calm_cond:
                    calm_streak += 1
                    if calm_streak >= 2:
                        alert_active = False
                        calm_streak = 0
                else:
                    calm_streak = 0
            abstain = alert_active

        elif policy == "B4_Fair_Full_CUSUM_EWMA":
            did_audit = True
            ctrl_cost = costs.c_orth_audit
            sig = (1.0 - costs.orth_weight) * sp + costs.orth_weight * so
            ewma_anchor = (1.0 - b4_alpha) * ewma_anchor + b4_alpha * sig
            cusum = max(0.0, cusum + (sig - (ewma_anchor + b4_k)))
            abstain = cusum >= b4_h

        elif policy == "B1_Calibrated_Primary_Thresh":
            ctrl_cost = costs.c_cheap_probe
            abstain = sp > b1_thresh

        elif policy == "B2_Fixed_Duty_Cycle":
            ctrl_cost = 0.0
            abstain = (step % 3 == 0)

        elif policy == "B3_Random_Abstention":
            ctrl_cost = 0.0
            abstain = rng_b3.random() < b3_rate

        elif policy == "B0_Always_Act":
            ctrl_cost = 0.0
            abstain = False
        else:
            raise ValueError(f"Unknown policy: {policy}")

        if abstain:
            if budget < ctrl_cost:
                halted = True
                net_utility -= costs.c_type1_abstain
                continue
            budget -= ctrl_cost
            ctrl_cost_total += ctrl_cost
            if did_audit:
                audit_steps += 1
            net_utility -= costs.c_type1_abstain
            cusum = max(0.0, cusum - 0.08)
        else:
            needed = ctrl_cost + act_cost
            if budget < needed or (use_reserve and budget - needed < reserve_floor):
                halted = True
                net_utility -= costs.c_type1_abstain
                continue
            budget -= needed
            ctrl_cost_total += ctrl_cost
            action_cost_total += act_cost
            active_steps += 1
            if did_audit:
                audit_steps += 1
            if crash[step]:
                critical_errors += 1
                net_utility -= costs.c_type2_crash
                if budget < costs.crash_budget_hit:
                    budget = 0.0
                    crash_bankrupt = True
                    halted = True
                else:
                    budget -= costs.crash_budget_hit
            else:
                net_utility += gain[step]

    return {
        "Regime": regime,
        "Policy": policy,
        "Net_Util": net_utility,
        "Ctrl_Cost": ctrl_cost_total,
        "Action_Cost": action_cost_total,
        "Active_Steps": active_steps,
        "Audit_Steps": audit_steps,
        "Steps": steps,
        "Crit_Err": critical_errors,
        "Final_Budget": budget,
        "Budget_Cap": budget_cap,
        "Safe_Run": 1 if ((not crash_bankrupt) and (critical_errors <= 2)) else 0,
        "Reserve_Intact": 1 if (budget >= reserve_floor - 1e-6) else 0,
    }


def aggregate_rows(subset: list[dict]) -> dict:
    n = len(subset)
    utils = [r["Net_Util"] for r in subset]
    tot_act = sum(r["Action_Cost"] for r in subset)
    tot_ctrl = sum(r["Ctrl_Cost"] for r in subset)
    tot_active_steps = sum(r["Active_Steps"] for r in subset)
    tot_audits = sum(r["Audit_Steps"] for r in subset)
    tot_steps = sum(r["Steps"] for r in subset)
    tot_err = sum(r["Crit_Err"] for r in subset)
    return {
        "Util": sum(utils) / n,
        "Std": statistics.stdev(utils) if n > 1 else 0.0,
        "Cov_Pct": 100.0 * tot_active_steps / max(1, tot_steps),
        "Err": tot_err / n,
        "Err_Rate": 100.0 * tot_err / max(1, tot_active_steps),
        "Ovh_Pct": 100.0 * tot_ctrl / max(1e-9, tot_act),
        "Aud_Pct": 100.0 * tot_audits / max(1, tot_steps),
        "Budg": sum(r["Final_Budget"] for r in subset) / n,
        "Budg_Pct": 100.0 * sum(r["Final_Budget"] / r["Budget_Cap"] for r in subset) / n,
        "Safe_Pct": 100.0 * sum(r["Safe_Run"] for r in subset) / n,
        "Res_Pct": 100.0 * sum(r["Reserve_Intact"] for r in subset) / n,
    }


# =====================================================================
# SUITE 1: SYNTHETIC STRATIFIED BENCHMARK
# =====================================================================

def generate_synthetic_episode(seed: int, regime: str, steps: int = 120) -> dict:
    reg_idx = SYNTH_REGIMES.index(regime)
    rng = random.Random(seed * 100 + reg_idx)
    s_prim, s_orth, gain, crash = [], [], [], []
    act_mult = 1.20 if regime == "Delayed_Reward_Trap" else 1.0

    for step in range(steps):
        if regime == "Nominal_Stationary":
            d = clip(0.18 + 0.06 * math.sin(step / 9.0) + rng.gauss(0.0, 0.05), 0.02, 0.95)
            g = rng.uniform(1.3, 2.0)
            sp = clip(d + rng.gauss(0.0, 0.14), 0.0, 1.0)
        elif regime == "Abrupt_Shift":
            d = clip((0.18 if step < 55 else 0.78) + rng.gauss(0.0, 0.06), 0.02, 0.98)
            g = rng.uniform(1.4, 2.2)
            sp = clip(d + rng.gauss(0.0, 0.14), 0.0, 1.0)
        elif regime == "Slow_Drift":
            d = clip(0.15 + 0.65 * (step / steps) + rng.gauss(0.0, 0.05), 0.02, 0.98)
            g = rng.uniform(1.4, 2.2)
            sp = clip(d + rng.gauss(0.0, 0.14), 0.0, 1.0)
        elif regime == "Delayed_Reward_Trap":
            d = clip(0.20 + rng.gauss(0.0, 0.05), 0.02, 0.90)
            g = rng.uniform(3.2, 4.4) if (step % 12) >= 8 else rng.uniform(1.0, 1.5)
            sp = clip(d + 0.26 + rng.gauss(0.0, 0.12), 0.0, 1.0)
        else:
            raise ValueError(regime)
        so = clip(d + rng.gauss(0.0, 0.10), 0.0, 1.0)
        is_crash = rng.random() < max(0.0, (d - 0.42) * 1.35)
        s_prim.append(sp)
        s_orth.append(so)
        gain.append(g)
        crash.append(is_crash)

    return {"regime": regime, "s_prim": s_prim, "s_orth": s_orth, "gain": gain, "crash": crash, "act_mult": act_mult}


def run_synthetic_suite(cal_n: int = 15, test_n: int = 50, verbose: bool = True) -> dict:
    costs = BenchmarkCosts()
    budget_cap = 95.0
    cal_eps = [generate_synthetic_episode(s, r) for s in range(0, cal_n) for r in SYNTH_REGIMES]

    base = {"mu_ref": 0.28, "cusum_hi": 0.45, "b1_thresh": 0.40, "b4_alpha": 0.15, "b4_k": 0.10, "b4_h": 0.40, "ewma_init": 0.20}

    best_b1_u, best_b1 = -1e18, 0.40
    for th in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        p = dict(base, b1_thresh=th)
        u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "B1_Calibrated_Primary_Thresh", budget_cap, costs, p, e["act_mult"])["Net_Util"] for e in cal_eps) / len(cal_eps)
        if u > best_b1_u:
            best_b1_u, best_b1 = u, th

    best_b4_u, best_b4 = -1e18, (0.15, 0.10, 0.40)
    for a in [0.05, 0.10, 0.15]:
        for k in [0.04, 0.08, 0.12, 0.16]:
            for h in [0.25, 0.35, 0.45, 0.60]:
                p = dict(base, b4_alpha=a, b4_k=k, b4_h=h)
                u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "B4_Fair_Full_CUSUM_EWMA", budget_cap, costs, p, e["act_mult"])["Net_Util"] for e in cal_eps) / len(cal_eps)
                if u > best_b4_u:
                    best_b4_u, best_b4 = u, (a, k, h)

    best_3i_u, best_3i = -1e18, (0.28, 0.45)
    for mu in [0.24, 0.28, 0.32, 0.36]:
        for h in [0.30, 0.40, 0.50, 0.60]:
            p = dict(base, mu_ref=mu, cusum_hi=h)
            u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "3_Invariants_Full", budget_cap, costs, p, e["act_mult"])["Net_Util"] for e in cal_eps) / len(cal_eps)
            if u > best_3i_u:
                best_3i_u, best_3i = u, (mu, h)

    params = dict(base, mu_ref=best_3i[0], cusum_hi=best_3i[1], b1_thresh=best_b1, b4_alpha=best_b4[0], b4_k=best_b4[1], b4_h=best_b4[2])

    policies = [
        "3_Invariants_Full",
        "Abl_No_Reserve_80_20",
        "Abl_No_Lazy_Gating",
        "Abl_EWMA_Anchor",
        "B4_Fair_Full_CUSUM_EWMA",
        "B1_Calibrated_Primary_Thresh",
        "B2_Fixed_Duty_Cycle",
        "B3_Random_Abstention",
    ]

    rows = []
    for seed in range(1000, 1000 + test_n):
        for ri, reg in enumerate(SYNTH_REGIMES):
            ep = generate_synthetic_episode(seed, reg)
            for pol in policies:
                rows.append(
                    run_policy_stream(
                        ep["s_prim"], ep["s_orth"], ep["crash"], ep["gain"],
                        pol, budget_cap, costs, params,
                        act_cost_mult=ep["act_mult"],
                        b3_seed=seed * 100 + ri + 99999,
                        regime=reg,
                    )
                )

    min_budg = min(r["Final_Budget"] for r in rows)
    assert min_budg >= 0.0, f"Negative budget detected: {min_budg}"

    stats = []
    for pol in policies:
        st = aggregate_rows([r for r in rows if r["Policy"] == pol])
        st["Policy"] = pol
        stats.append(st)
    stats.sort(key=lambda x: x["Util"], reverse=True)

    if verbose:
        print("\n=== SUITE 1: SYNTHETIC STRATIFIED BENCHMARK (N={} UNSEEN SEEDS x 4 REGIMES) ===".format(test_n))
        print(f"Calibrated on seeds 0..{cal_n-1}: mu={params['mu_ref']}, h={params['cusum_hi']} | B1={params['b1_thresh']} | B4=({params['b4_alpha']},{params['b4_k']},{params['b4_h']})")
        hdr = f"{'Policy':28s} | {'Util':>6s} | {'Std':>5s} | {'Cov%':>5s} | {'Err':>4s} | {'Err%':>5s} | {'Ovh%':>5s} | {'Aud%':>5s} | {'Budg':>5s} | {'Safe%':>5s} | {'Res%':>5s}"
        print(hdr)
        print("-" * len(hdr))
        for st in stats:
            print(
                f"{st['Policy']:28s} | {st['Util']:6.2f} | {st['Std']:5.2f} | {st['Cov_Pct']:5.1f} | "
                f"{st['Err']:4.2f} | {st['Err_Rate']:5.2f} | {st['Ovh_Pct']:5.2f} | {st['Aud_Pct']:5.1f} | "
                f"{st['Budg']:5.1f} | {st['Safe_Pct']:5.1f} | {st['Res_Pct']:5.1f}"
            )
        print(f"[CHECK] Synthetic min Final_Budget: {min_budg:.4f}")

    return {"params": params, "stats": stats, "min_budget": min_budg}


# =====================================================================
# SUITE 2: REAL MULTI-SCALE NON-STATIONARY BENCHMARKS (FRED CSVs)
# =====================================================================

def _find_dir_for_fred(explicit_dir: str | None) -> str | None:
    dirs = [explicit_dir] if explicit_dir else DEFAULT_SEARCH_DIRS
    for d in dirs:
        if d and os.path.isdir(d) and all(os.path.isfile(os.path.join(d, f)) for f in FRED_FILES):
            return d
    return None


def _load_fred_csv(path: str) -> list[tuple[str, float]]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for r in reader:
            if len(r) >= 2 and r[0].strip() and r[1].strip() not in ("", "."):
                try:
                    rows.append((r[0].strip(), float(r[1].strip())))
                except ValueError:
                    continue
    rows.sort(key=lambda x: x[0])
    return rows


def _build_fred_datasets(data_dir: str) -> list[dict]:
    # R1: US Macro Quarterly
    gdp_raw = _load_fred_csv(os.path.join(data_dir, "GDPC1.csv"))
    unemp_raw = _load_fred_csv(os.path.join(data_dir, "UNRATE.csv"))
    cpi_raw = _load_fred_csv(os.path.join(data_dir, "CPIAUCSL.csv"))
    to_q = lambda d: (int(d[:4]), (int(d[5:7]) - 1) // 3 + 1)
    gdp_q = {to_q(d): v for d, v in gdp_raw}
    unemp_acc: dict[tuple[int, int], list[float]] = {}
    for d, v in unemp_raw:
        unemp_acc.setdefault(to_q(d), []).append(v)
    cpi_acc: dict[tuple[int, int], list[float]] = {}
    for d, v in cpi_raw:
        cpi_acc.setdefault(to_q(d), []).append(v)
    keys = sorted(k for k in gdp_q if k in unemp_acc and k in cpi_acc)
    gdp = [gdp_q[k] for k in keys]
    unemp = [sum(unemp_acc[k]) / len(unemp_acc[k]) for k in keys]
    cpi = [sum(cpi_acc[k]) / len(cpi_acc[k]) for k in keys]
    n = len(keys)
    gdp_g = [0.0] + [(gdp[i] / gdp[i - 1] - 1.0) * 100.0 for i in range(1, n)]
    d_unemp = [0.0] + [unemp[i] - unemp[i - 1] for i in range(1, n)]
    infl_yoy = [0.0] * 4 + [(cpi[i] / cpi[i - 4] - 1.0) * 100.0 for i in range(4, n)]
    d_infl = [0.0] + [infl_yoy[i] - infl_yoy[i - 1] for i in range(1, n)]
    lag_du = [0.0] + d_unemp[:-1]
    lag_di = [0.0] + d_infl[:-1]
    w1 = 16
    cal1 = w1 + int(0.40 * (n - w1))
    su1 = causal_rolling_std(lag_du, 12, cal1)
    si1 = causal_rolling_std(lag_di, 12, cal1)
    r1 = {
        "name": "R1_US_Macro_Quarterly",
        "dates": [f"{y}-Q{q}" for y, q in keys][w1:],
        "s_prim": [clip(max(0.0, lag_du[i]) / (2.5 * su1[i]), 0.0, 1.0) for i in range(w1, n)],
        "s_orth": [clip(abs(lag_di[i]) / (2.5 * si1[i]), 0.0, 1.0) for i in range(w1, n)],
        "crash": [gdp_g[i] < -0.25 for i in range(w1, n)],
        "gain": [clip(0.9 + gdp_g[i], 0.4, 2.5) for i in range(w1, n)],
    }

    # R2: US Industrial Monthly
    ind_raw = _load_fred_csv(os.path.join(data_dir, "INDPRO.csv"))
    fed_raw = _load_fred_csv(os.path.join(data_dir, "FEDFUNDS.csv"))
    ind_m = {d[:7]: v for d, v in ind_raw}
    un_m = {d[:7]: v for d, v in unemp_raw}
    fed_m = {d[:7]: v for d, v in fed_raw}
    k2 = sorted(k for k in ind_m if k in un_m and k in fed_m)
    ind = [ind_m[k] for k in k2]
    un2 = [un_m[k] for k in k2]
    fed = [fed_m[k] for k in k2]
    n2 = len(k2)
    ind_g = [0.0] + [(ind[i] / ind[i - 1] - 1.0) * 100.0 for i in range(1, n2)]
    lag_ig = [0.0] + ind_g[:-1]
    lag_mom2 = [0.0, 0.0] + [-(ind_g[i - 1] + ind_g[i - 2]) / 2.0 for i in range(2, n2)]
    lag_mac = [0.0] * 7 + [max(0.0, un2[i - 1] - un2[i - 4]) + 0.20 * max(0.0, fed[i - 1] - fed[i - 7]) for i in range(7, n2)]
    w2 = 30
    cal2 = w2 + int(0.40 * (n2 - w2))
    sp2 = causal_rolling_std(lag_ig, 24, cal2)
    so2 = causal_expanding_std(lag_mac, 24, cal2)
    r2 = {
        "name": "R2_US_Industrial_Monthly",
        "dates": k2[w2:],
        "s_prim": [clip(max(0.0, lag_mom2[i]) / (2.0 * sp2[i]), 0.0, 1.0) for i in range(w2, n2)],
        "s_orth": [clip(lag_mac[i] / (2.5 * so2[i]), 0.0, 1.0) for i in range(w2, n2)],
        "crash": [ind_g[i] < -0.75 for i in range(w2, n2)],
        "gain": [clip(1.2 + ind_g[i], 0.4, 2.5) for i in range(w2, n2)],
    }

    # R3: Financial Weekly
    nas_raw = _load_fred_csv(os.path.join(data_dir, "NASDAQCOM.csv"))
    vix_raw = _load_fred_csv(os.path.join(data_dir, "VIXCLS.csv"))
    to_w = lambda d: datetime.date.fromisoformat(d).isocalendar()[:2]
    nas_w, nas_d, vix_w = {}, {}, {}
    for d, v in nas_raw:
        wk = to_w(d)
        nas_w[wk] = v
        nas_d[wk] = d
    for d, v in vix_raw:
        vix_w[to_w(d)] = v
    k3 = sorted(k for k in nas_w if k in vix_w)
    nas = [nas_w[k] for k in k3]
    vix = [vix_w[k] for k in k3]
    n3 = len(k3)
    ret = [0.0] + [(nas[i] / nas[i - 1] - 1.0) * 100.0 for i in range(1, n3)]
    lag_ret = [0.0] + ret[:-1]
    lag_vol4 = [0.0] * 5 + [statistics.stdev(ret[i - 4 : i]) for i in range(5, n3)]
    lag_vix = [vix[0]] + vix[:-1]
    w3 = 56
    cal3 = w3 + int(0.40 * (n3 - w3))
    sr3 = causal_expanding_std(lag_ret, 52, cal3)
    vix_p25 = sorted(lag_vix[w3:cal3])[len(lag_vix[w3:cal3]) // 4]
    vix_exc = [max(0.0, v - vix_p25) for v in lag_vix]
    sv3 = causal_expanding_std(vix_exc, 52, cal3)
    r3 = {
        "name": "R3_Financial_Weekly",
        "dates": [nas_d[k] for k in k3][w3:],
        "s_prim": [clip(lag_vol4[i] / (2.5 * sr3[i]), 0.0, 1.0) for i in range(w3, n3)],
        "s_orth": [clip(vix_exc[i] / (2.5 * sv3[i]), 0.0, 1.0) for i in range(w3, n3)],
        "crash": [ret[i] < -4.0 for i in range(w3, n3)],
        "gain": [clip(1.3 + 0.15 * ret[i], 0.4, 2.5) for i in range(w3, n3)],
    }
    return [r1, r2, r3]


def run_real_suite(data_dir: str | None = None, verbose: bool = True) -> dict | None:
    found = _find_dir_for_fred(data_dir)
    if not found:
        if verbose:
            print("\n[SKIP] Suite 2 (Real FRED): 7 FRED CSVs not found. See data/README.md.")
        return None

    costs = BenchmarkCosts()
    datasets = _build_fred_datasets(found)
    min_budg = 1e18

    if verbose:
        print(f"\n=== SUITE 2: REAL MULTI-SCALE BENCHMARKS (FRED CSVs from {found}) ===")

    for ds in datasets:
        n = len(ds["s_prim"])
        sp_idx = int(0.40 * n)
        sp_cal, so_cal, cr_cal, gn_cal = ds["s_prim"][:sp_idx], ds["s_orth"][:sp_idx], ds["crash"][:sp_idx], ds["gain"][:sp_idx]
        sp_oos, so_oos, cr_oos, gn_oos = ds["s_prim"][sp_idx:], ds["s_orth"][sp_idx:], ds["crash"][sp_idx:], ds["gain"][sp_idx:]
        cal_cap = 0.80 * len(sp_cal)
        oos_cap = 0.80 * len(sp_oos)

        base = {"mu_ref": 0.25, "cusum_hi": 0.45, "b1_thresh": 0.35, "b4_alpha": 0.10, "b4_k": 0.08, "b4_h": 0.40, "ewma_init": 0.15}
        best_b1_u, best_b1 = -1e18, 0.35
        for th in [0.10, 0.18, 0.26, 0.35, 0.45, 0.55, 0.65]:
            u = run_policy_stream(sp_cal, so_cal, cr_cal, gn_cal, "B1_Calibrated_Primary_Thresh", cal_cap, costs, dict(base, b1_thresh=th))["Net_Util"]
            if u > best_b1_u:
                best_b1_u, best_b1 = u, th
        best_b4_u, best_b4 = -1e18, (0.10, 0.08, 0.40)
        for a in [0.05, 0.10, 0.15]:
            for k in [0.03, 0.06, 0.10, 0.15]:
                for h in [0.15, 0.25, 0.40, 0.60]:
                    u = run_policy_stream(sp_cal, so_cal, cr_cal, gn_cal, "B4_Fair_Full_CUSUM_EWMA", cal_cap, costs, dict(base, b4_alpha=a, b4_k=k, b4_h=h))["Net_Util"]
                    if u > best_b4_u:
                        best_b4_u, best_b4 = u, (a, k, h)
        best_3i_u, best_3i = -1e18, (0.25, 0.45)
        for mu in [0.14, 0.20, 0.26, 0.32, 0.40]:
            for h in [0.20, 0.30, 0.45, 0.60, 0.80]:
                u = run_policy_stream(sp_cal, so_cal, cr_cal, gn_cal, "3_Invariants_Full", cal_cap, costs, dict(base, mu_ref=mu, cusum_hi=h))["Net_Util"]
                if u > best_3i_u:
                    best_3i_u, best_3i = u, (mu, h)
        params = dict(base, mu_ref=best_3i[0], cusum_hi=best_3i[1], b1_thresh=best_b1, b4_alpha=best_b4[0], b4_k=best_b4[1], b4_h=best_b4[2])

        policies = [
            "3_Invariants_Full", "Abl_No_Reserve_80_20", "Abl_No_Lazy_Gating",
            "Abl_EWMA_Anchor", "B4_Fair_Full_CUSUM_EWMA", "B1_Calibrated_Primary_Thresh",
            "B2_Fixed_Duty_Cycle", "B0_Always_Act",
        ]
        res = [run_policy_stream(sp_oos, so_oos, cr_oos, gn_oos, pol, oos_cap, costs, params) for pol in policies]
        b3_runs = [run_policy_stream(sp_oos, so_oos, cr_oos, gn_oos, "B3_Random_Abstention", oos_cap, costs, params, b3_seed=1000 + s) for s in range(200)]
        min_budg = min(min_budg, min(r["Final_Budget"] for r in res), min(r["Final_Budget"] for r in b3_runs))

        agg_list = []
        for r in res:
            st = aggregate_rows([r])
            st["Policy"] = r["Policy"]
            agg_list.append(st)
        b3_st = aggregate_rows(b3_runs)
        b3_st["Policy"] = "B3_Random_Abst (N=200)"
        agg_list.append(b3_st)
        agg_list.sort(key=lambda x: x["Util"], reverse=True)

        if verbose:
            print(f"\n-- {ds['name']} | OOS {ds['dates'][sp_idx]}..{ds['dates'][-1]} (T={len(sp_oos)}) --")
            hdr = f"{'Policy':28s} | {'Util':>7s} | {'Cov%':>5s} | {'Err':>5s} | {'Err%':>5s} | {'Ovh%':>5s} | {'Aud%':>5s} | {'Bdg%':>5s} | {'Res%':>5s}"
            print(hdr)
            print("-" * len(hdr))
            for st in agg_list:
                print(
                    f"{st['Policy']:28s} | {st['Util']:7.1f} | {st['Cov_Pct']:5.1f} | {st['Err']:5.1f} | "
                    f"{st['Err_Rate']:5.2f} | {st['Ovh_Pct']:5.2f} | {st['Aud_Pct']:5.1f} | {st['Budg_Pct']:5.1f} | {st['Res_Pct']:5.1f}"
                )

    assert min_budg >= 0.0, f"Negative budget detected: {min_budg}"
    if verbose:
        print(f"\n[CHECK] Real suite min Final_Budget: {min_budg:.4f}")
    return {"min_budget": min_budg}


# =====================================================================
# SUITE 3: REAL LLM INFERENCE + ORTHOGONAL VERIFIER TRACES
# =====================================================================

def _find_llm_csvs(explicit_dir: str | None) -> tuple[str | None, list[str]]:
    dirs = [explicit_dir] if explicit_dir else DEFAULT_SEARCH_DIRS
    fred_set = set(FRED_FILES)
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        csvs = sorted(f for f in os.listdir(d) if f.lower().endswith(".csv") and f not in fred_set)
        if len(csvs) >= 2:
            return d, csvs
    return None, []


def _load_atlas_csv(path: str) -> dict:
    items = {}
    model_name = os.path.basename(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                iid = str(r["item_id"]).strip()
                if r.get("model"):
                    model_name = str(r["model"]).strip()
                items[iid] = {
                    "domain": str(r["domain"]).strip(),
                    "answer": str(r["answer"]).strip().upper(),
                    "is_correct": str(r["is_correct"]).strip().lower() in {"true", "1", "yes"},
                    "confidence": clip(float(r["confidence"]), 0.0, 100.0),
                }
            except (ValueError, KeyError):
                continue
    return {"file": os.path.basename(path), "model": model_name, "items": items}


def _sample_llm_ep(easy: list[dict], hard: list[dict], all_p: list[dict], regime: str, steps: int, seed: int) -> dict:
    rng = random.Random(seed)
    e, h, a = list(easy), list(hard), list(all_p)
    rng.shuffle(e)
    rng.shuffle(h)
    rng.shuffle(a)
    if regime == "In_Domain_Calm":
        seq = e[:steps]
    elif regime == "Abrupt_OOD_Shift":
        seq = e[: steps // 2] + h[: steps - steps // 2]
    elif regime == "Gradual_Domain_Drift":
        seq, ei, hi = [], 0, 0
        for t in range(steps):
            if rng.random() < (t / max(1, steps - 1)) and hi < len(h):
                seq.append(h[hi]); hi += 1
            elif ei < len(e):
                seq.append(e[ei]); ei += 1
            elif hi < len(h):
                seq.append(h[hi]); hi += 1
    else:
        seq = a[:steps]
    return {
        "regime": regime,
        "s_prim": [x["s_prim"] for x in seq],
        "s_orth": [x["s_orth"] for x in seq],
        "crash": [x["crash"] for x in seq],
        "gain": [1.50] * len(seq),
    }


def run_llm_suite(data_dir: str | None = None, verbose: bool = True) -> dict | None:
    found, csvs = _find_llm_csvs(data_dir)
    if not found:
        if verbose:
            print("\n[SKIP] Suite 3 (Real LLM Traces): need >=2 Atlas CSVs. See data/README.md.")
        return None

    models = []
    for f in csvs:
        m = _load_atlas_csv(os.path.join(found, f))
        vals = list(m["items"].values())
        m["acc"] = 100.0 * sum(1 for x in vals if x["is_correct"]) / max(1, len(vals))
        m["auroc"] = compute_auroc([x["is_correct"] for x in vals], [x["confidence"] for x in vals])
        models.append(m)
    models.sort(key=lambda x: x["acc"])

    costs = BenchmarkCosts(c_type2_crash=8.0, crash_budget_hit=2.5)
    min_budg = 1e18

    if verbose:
        print(f"\n=== SUITE 3: REAL LLM INFERENCE + VERIFIER TRACES ({len(models)} models from {found}) ===")

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            gen_m, ver_m = models[i], models[j]
            common = sorted(set(gen_m["items"]) & set(ver_m["items"]))
            rho = compute_error_correlation(
                [gen_m["items"][k]["is_correct"] for k in common],
                [ver_m["items"][k]["is_correct"] for k in common],
            )
            env_report = screen_operating_envelope(gen_m["auroc"], rho, has_temporal_drift=True)

            # Stratified disjoint 40/60 split per domain
            by_dom: dict[str, list[str]] = {}
            for k in common:
                by_dom.setdefault(gen_m["items"][k]["domain"], []).append(k)
            rng_sp = random.Random(42)
            cal_dom, oos_dom = {}, {}
            cal_set, oos_set = set(), set()
            for d in sorted(by_dom):
                ids = list(by_dom[d])
                rng_sp.shuffle(ids)
                cut = int(0.40 * len(ids))
                cal_dom[d], oos_dom[d] = ids[:cut], ids[cut:]
                cal_set.update(ids[:cut]); oos_set.update(ids[cut:])
            assert cal_set.isdisjoint(oos_set), "Calibration/OOS item leakage!"

            dom_acc = sorted(
                ((sum(1 for k in cal_dom[d] if gen_m["items"][k]["is_correct"]) / max(1, len(cal_dom[d])), d) for d in sorted(cal_dom)),
                reverse=True,
            )
            easy_d = [d for _, d in dom_acc[: len(dom_acc) // 2]]
            hard_d = [d for _, d in dom_acc[len(dom_acc) // 2 :]]

            def mk_rec(k: str) -> dict:
                g, v = gen_m["items"][k], ver_m["items"][k]
                cv = v["confidence"] / 100.0
                so = (0.50 + 0.50 * cv) if (g["answer"] != v["answer"]) else (0.50 * (1.0 - cv))
                return {"s_prim": clip(1.0 - g["confidence"] / 100.0, 0.0, 1.0), "s_orth": clip(so, 0.0, 1.0), "crash": not g["is_correct"]}

            cal_easy = [mk_rec(k) for d in easy_d for k in cal_dom[d]]
            cal_hard = [mk_rec(k) for d in hard_d for k in cal_dom[d]]
            oos_easy = [mk_rec(k) for d in easy_d for k in oos_dom[d]]
            oos_hard = [mk_rec(k) for d in hard_d for k in oos_dom[d]]

            t_cal = min(120, len(cal_easy), len(cal_hard))
            t_oos = min(150, len(oos_easy), len(oos_hard))
            cal_eps = [_sample_llm_ep(cal_easy, cal_hard, cal_easy + cal_hard, reg, t_cal, 10 + s * 10 + ri) for s in range(3) for ri, reg in enumerate(LLM_REGIMES)]
            oos_eps = [_sample_llm_ep(oos_easy, oos_hard, oos_easy + oos_hard, reg, t_oos, 5000 + s * 10 + ri) for s in range(12) for ri, reg in enumerate(LLM_REGIMES)]

            sp_med = sorted(x["s_prim"] for x in cal_easy + cal_hard)[len(cal_easy + cal_hard) // 2]
            base = {"mu_ref": 0.25, "cusum_hi": 0.45, "b1_thresh": 0.25, "b4_alpha": 0.10, "b4_k": 0.08, "b4_h": 0.40, "ewma_init": 0.15}
            cal_cap = 0.80 * t_cal
            oos_cap = 0.80 * t_oos

            best_b1_u, best_b1 = -1e18, 0.25
            for th in [0.05, 0.10, 0.15, 0.22, 0.30, 0.40, 0.55]:
                u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "B1_Calibrated_Primary_Thresh", cal_cap, costs, dict(base, b1_thresh=th), sig_hi_delta=0.22, trigger_sp_override=max(0.10, sp_med), b3_rate=0.35)["Net_Util"] for e in cal_eps) / len(cal_eps)
                if u > best_b1_u:
                    best_b1_u, best_b1 = u, th
            best_b4_u, best_b4 = -1e18, (0.10, 0.08, 0.40)
            for a in [0.05, 0.10, 0.15]:
                for k in [0.04, 0.08, 0.14]:
                    for h in [0.20, 0.35, 0.55, 0.80]:
                        u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "B4_Fair_Full_CUSUM_EWMA", cal_cap, costs, dict(base, b4_alpha=a, b4_k=k, b4_h=h), sig_hi_delta=0.22, trigger_sp_override=max(0.10, sp_med), b3_rate=0.35)["Net_Util"] for e in cal_eps) / len(cal_eps)
                        if u > best_b4_u:
                            best_b4_u, best_b4 = u, (a, k, h)
            best_3i_u, best_3i = -1e18, (0.25, 0.45)
            for mu in [0.16, 0.24, 0.32, 0.42, 0.52]:
                for h in [0.25, 0.40, 0.60, 0.85]:
                    u = sum(run_policy_stream(e["s_prim"], e["s_orth"], e["crash"], e["gain"], "3_Invariants_Full", cal_cap, costs, dict(base, mu_ref=mu, cusum_hi=h), sig_hi_delta=0.22, trigger_sp_override=max(0.10, sp_med), b3_rate=0.35)["Net_Util"] for e in cal_eps) / len(cal_eps)
                    if u > best_3i_u:
                        best_3i_u, best_3i = u, (mu, h)
            params = dict(base, mu_ref=best_3i[0], cusum_hi=best_3i[1], b1_thresh=best_b1, b4_alpha=best_b4[0], b4_k=best_b4[1], b4_h=best_b4[2])
            trig_sp = clip(max(sp_med, best_3i[0] - 0.08), 0.08, 0.45)

            policies = [
                "3_Invariants_Full", "Abl_No_Reserve_80_20", "Abl_No_Lazy_Gating",
                "Abl_EWMA_Anchor", "B4_Fair_Full_CUSUM_EWMA", "B1_Calibrated_Primary_Thresh", "B0_Always_Act",
            ]
            rows = []
            for ei, ep in enumerate(oos_eps):
                if ep["regime"] == "Mixed_IID":
                    continue
                for pol in policies:
                    rows.append(
                        run_policy_stream(
                            ep["s_prim"], ep["s_orth"], ep["crash"], ep["gain"],
                            pol, oos_cap, costs, params,
                            sig_hi_delta=0.22, trigger_sp_override=trig_sp,
                            b3_rate=0.35, b3_seed=90000 + ei, regime=ep["regime"],
                        )
                    )
            min_budg = min(min_budg, min(r["Final_Budget"] for r in rows))

            if verbose:
                print(f"\n-- PAIR: {gen_m['model']} (AUROC={gen_m['auroc']:.3f}) -> {ver_m['model']} (rho={rho:+.3f}) --")
                print(f"   Pre-screen verdict: {env_report.status.value} | {env_report.rationale}")
                stats = []
                for pol in policies:
                    st = aggregate_rows([r for r in rows if r["Policy"] == pol])
                    st["Policy"] = pol
                    stats.append(st)
                stats.sort(key=lambda x: x["Util"], reverse=True)
                hdr = f"   {'Policy':28s} | {'Util':>6s} | {'Cov%':>5s} | {'Err%':>5s} | {'Ovh%':>5s} | {'Aud%':>5s} | {'Res%':>5s}"
                print(hdr)
                print("   " + "-" * (len(hdr) - 3))
                for st in stats:
                    print(
                        f"   {st['Policy']:28s} | {st['Util']:6.1f} | {st['Cov_Pct']:5.1f} | "
                        f"{st['Err_Rate']:5.2f} | {st['Ovh_Pct']:5.2f} | {st['Aud_Pct']:5.1f} | {st['Res_Pct']:5.1f}"
                    )

    assert min_budg >= 0.0, f"Negative budget detected: {min_budg}"
    if verbose:
        print(f"\n[CHECK] LLM suite min Final_Budget: {min_budg:.4f}")
    return {"min_budget": min_budg}


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-Aware Agentic Sobriety Benchmarks")
    parser.add_argument("--suite", choices=["all", "synthetic", "real", "llm"], default="all")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing FRED and/or LLM CSVs")
    args = parser.parse_args()

    if args.suite in ("all", "synthetic"):
        run_synthetic_suite()
    if args.suite in ("all", "real"):
        run_real_suite(args.data_dir)
    if args.suite in ("all", "llm"):
        run_llm_suite(args.data_dir)


if __name__ == "__main__":
    main()
