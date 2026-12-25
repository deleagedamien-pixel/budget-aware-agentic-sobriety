#!/usr/bin/env python3
"""
example_agent.py
Complete, zero-dependency, runnable example showing how to wire SobrietyController
around a sequential LLM agent with an expensive orthogonal verifier:
  1. Calibrate on labeled historical logs (automatic operating-envelope pre-screen)
  2. Run an online loop through calm -> degraded crisis -> calm recovery -> reserve HALT
  3. Reset cleanly for the next budget window

Run directly:
  python example_agent.py
"""

from __future__ import annotations

import random

from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    calibrate_controller,
    llm_risk_signals,
)


def _simulate_step(rng: random.Random, is_crisis: bool) -> dict:
    """Mock one agent task: returns generator output, verifier output, and ground truth."""
    truth = "A"
    if not is_crisis:
        gen_ok = rng.random() < 0.94
        gen_conf = rng.uniform(0.78, 0.96) if gen_ok else rng.uniform(0.35, 0.62)
        ver_ok = rng.random() < 0.96
    else:
        gen_ok = rng.random() < 0.30
        gen_conf = rng.uniform(0.65, 0.85) if gen_ok else rng.uniform(0.25, 0.58)
        ver_ok = rng.random() < 0.92

    gen_ans = truth if gen_ok else "B"
    ver_ans = truth if ver_ok else "C"
    ver_conf = rng.uniform(0.80, 0.97) if ver_ok else rng.uniform(0.45, 0.70)
    return {
        "gen_ans": gen_ans,
        "gen_conf": gen_conf,
        "ver_ans": ver_ans,
        "ver_conf": ver_conf,
        "gen_ok": gen_ok,
        "ver_ok": ver_ok,
    }


def run_demo(verbose: bool = True) -> dict:
    # ------------------------------------------------------------------
    # 1. CALIBRATION ON LABELED HISTORY (60 past tasks: 40 calm + 20 OOD)
    # ------------------------------------------------------------------
    cal_rng = random.Random(7)
    cal_records = [_simulate_step(cal_rng, is_crisis=(t >= 40)) for t in range(60)]

    cal_sp, cal_so = [], []
    for r in cal_records:
        sp, so = llm_risk_signals(r["gen_conf"], r["gen_ans"], r["ver_ans"], r["ver_conf"])
        cal_sp.append(sp)
        cal_so.append(so)

    base_cfg = ControllerConfig(
        budget_cap=45.0,             # Total budget for the live session
        reserve_ratio=0.20,          # Protect 20% (= 9.0) for safe handoff/shutdown
        c_action=1.0,
        c_cheap_probe=0.003,
        c_orth_audit=0.08,
        max_crash_budget_hit=2.5,    # Provisioned before ACT so crashes never pierce reserve
    )
    cal = calibrate_controller(
        s_prim=cal_sp,
        is_crash=[not r["gen_ok"] for r in cal_records],
        s_orth=cal_so,
        ver_correct=[r["ver_ok"] for r in cal_records],
        base_config=base_cfg,
        gain=1.5,
        c_type1_abstain=0.25,
        c_type2_crash=10.0,
        crash_budget_hit=2.5,
        has_temporal_drift=True,
    )

    if verbose:
        env = cal.envelope
        print("=== 1. CALIBRATION & PRE-SCREEN ===")
        print(f"Envelope status : {env.status.value}")
        print(f"AUROC(primary)  : {env.auroc_prim:.3f} | Verifier error corr (rho): {env.error_corr:+.3f}")
        print(f"Calibrated      : mu_ref={cal.mu_ref:.2f}, cusum_hi={cal.cusum_hi:.2f}, trigger_sp={cal.trigger_sp:.2f}")
        print(f"Active flags    : {env.controller_flags()}\n")

    # ------------------------------------------------------------------
    # 2. LIVE ONLINE LOOP (80 tasks: 0..24 calm, 25..44 crisis, 45..79 calm)
    # ------------------------------------------------------------------
    ctrl = SobrietyController(cal.config)
    live_rng = random.Random(42)
    counts = {Action.ACT: 0, Action.ABSTAIN: 0, Action.HALT: 0}
    crashes_taken = 0
    crashes_avoided = 0

    if verbose:
        print("=== 2. LIVE SESSION TRACE (selected transitions) ===")

    prev_action = None
    for step in range(80):
        is_crisis = 25 <= step < 45
        task = _simulate_step(live_rng, is_crisis=is_crisis)

        # Primary probe is cheap: compute sp without calling the verifier yet.
        sp, _ = llm_risk_signals(task["gen_conf"])

        # Only invoke the expensive orthogonal verifier when the controller asks for it.
        so = None
        if ctrl.should_audit(sp):
            _, so = llm_risk_signals(
                task["gen_conf"], task["gen_ans"], task["ver_ans"], task["ver_conf"]
            )

        dec = ctrl.decide(sp=sp, so=so)
        counts[dec.action] += 1

        if dec.action == Action.ACT:
            if not task["gen_ok"]:
                crashes_taken += 1
                ctrl.record_outcome(is_crash=True, crash_budget_hit=2.5)
        elif not task["gen_ok"]:
            crashes_avoided += 1

        if verbose and (dec.action != prev_action or step in (0, 25, 45, 79)):
            phase = "CRISIS" if is_crisis else "CALM  "
            print(
                f"  step={step:02d} [{phase}] -> {dec.action.value:7s} "
                f"(reliable={str(dec.reliable):5s}, audit={str(dec.did_audit):5s}, "
                f"cusum={dec.cusum:.2f}, budget={ctrl.budget:5.2f}, reason={dec.reason})"
            )
        prev_action = dec.action

    st = ctrl.status()
    audit_rate = ctrl.audit_steps / max(1, ctrl.step_count)

    # ------------------------------------------------------------------
    # 3. HALT IS TERMINAL UNTIL EXPLICIT reset()
    # ------------------------------------------------------------------
    ctrl.reset()
    reset_ok = (not ctrl.halted) and (abs(ctrl.budget - cal.config.budget_cap) < 1e-9)

    if verbose:
        print("\n=== 3. SESSION SUMMARY ===")
        print(f"Actions         : ACT={counts[Action.ACT]}, ABSTAIN={counts[Action.ABSTAIN]}, HALT={counts[Action.HALT]}")
        print(f"Crashes         : taken={crashes_taken}, avoided_by_abstention_or_halt={crashes_avoided}")
        print(f"Verifier audits : {st['audit_steps']}/{st['step_count']} ({100.0 * audit_rate:.1f}%)")
        print(f"Final budget    : {st['budget']:.2f} / {cal.config.budget_cap:.2f} (floor={st['reserve_floor']:.2f}, intact={st['reserve_intact']})")
        print(f"After reset()   : halted={ctrl.halted}, budget={ctrl.budget:.2f}")

    return {
        "counts": counts,
        "crashes_taken": crashes_taken,
        "crashes_avoided": crashes_avoided,
        "audit_rate": audit_rate,
        "reserve_intact": st["reserve_intact"],
        "final_budget": st["budget"],
        "reserve_floor": st["reserve_floor"],
        "reset_ok": reset_ok,
    }


if __name__ == "__main__":
    run_demo(verbose=True)
