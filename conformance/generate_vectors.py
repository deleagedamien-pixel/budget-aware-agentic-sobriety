#!/usr/bin/env python3
"""
conformance/generate_vectors.py
Generates and verifies `conformance/conformance_vectors.json` from the canonical
Python reference implementation (`sobriety_controller.py`).

Every language port (Elixir, Rust, TypeScript, Go) must reproduce every vector
in `conformance_vectors.json` (exact actions, reasons, flags, errors, and floats
within <= 1e-12) in CI before being listed in README.md / README_FR.md.

Usage:
  python3 conformance/generate_vectors.py          # Generate / update JSON
  python3 conformance/generate_vectors.py --check  # Fail if JSON is out of sync

Copyright 2026 Damien Deleage
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import sobriety_controller as sc


SCHEMA_VERSION = "1.0"
CONTROLLER_VERSION = "v3"
FLOAT_TOLERANCE = 1e-12
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conformance_vectors.json")


def _decision_to_dict(dec: sc.Decision) -> dict[str, Any]:
    return {
        "action": dec.action.value,
        "reliable": dec.reliable,
        "did_audit": dec.did_audit,
        "ctrl_cost": dec.ctrl_cost,
        "signal": dec.signal,
        "cusum": dec.cusum,
        "budget_remaining": dec.budget_remaining,
        "reason": dec.reason,
    }


def _config_defaults() -> dict[str, Any]:
    return dataclasses.asdict(sc.ControllerConfig())


def _build_config_validation_cases() -> list[dict[str, Any]]:
    raw_cases = [
        ("budget_cap_zero", {"budget_cap": 0.0}),
        ("budget_cap_negative", {"budget_cap": -10.0}),
        ("reserve_ratio_negative", {"reserve_ratio": -0.01}),
        ("reserve_ratio_one", {"reserve_ratio": 1.0}),
        ("reserve_ratio_above_one", {"reserve_ratio": 1.25}),
        ("max_crash_budget_hit_negative", {"max_crash_budget_hit": -0.1}),
        ("cusum_hi_zero", {"cusum_hi": 0.0}),
        ("cusum_hi_negative", {"cusum_hi": -0.5}),
        ("cusum_max_below_cusum_hi", {"cusum_hi": 0.6, "cusum_max": 0.5}),
        ("heartbeat_zero", {"heartbeat": 0}),
        ("heartbeat_negative", {"heartbeat": -2}),
        ("hyst_steps_zero", {"hyst_steps": 0}),
        ("hyst_steps_negative", {"hyst_steps": -1}),
    ]
    results = []
    for name, overrides in raw_cases:
        cfg = sc.ControllerConfig(**overrides)
        try:
            sc.SobrietyController(cfg)
        except ValueError:
            results.append({
                "name": name,
                "config": overrides,
                "expect_error": True,
            })
        else:
            raise AssertionError(f"Expected ValueError for config validation case {name!r}")
    return results


def _build_llm_risk_signals_cases() -> list[dict[str, Any]]:
    valid_specs = [
        ("prob_only_no_verifier", {"gen_confidence": 0.85}),
        ("prob_boundary_zero", {"gen_confidence": 0.0}),
        ("prob_boundary_one", {"gen_confidence": 1.0}),
        ("pct_auto_detected", {"gen_confidence": 85.0}),
        ("pct_auto_100", {"gen_confidence": 100.0}),
        ("clip_negative_prob", {"gen_confidence": -0.25}),
        ("clip_pct_over_100", {"gen_confidence": 120.0}),
        ("explicit_scale_100_small_value", {"gen_confidence": 0.8, "confidence_scale": 100.0}),
        ("explicit_scale_1_clip_high", {"gen_confidence": 1.5, "confidence_scale": 1.0}),
        (
            "agreement_prob",
            {"gen_confidence": 0.80, "gen_answer": "A", "ver_answer": "A", "ver_confidence": 0.90},
        ),
        (
            "disagreement_prob",
            {"gen_confidence": 0.80, "gen_answer": "A", "ver_answer": "B", "ver_confidence": 0.90},
        ),
        (
            "agreement_default_ver_conf",
            {"gen_confidence": 0.70, "gen_answer": "C", "ver_answer": "C", "ver_confidence": None},
        ),
        (
            "disagreement_default_ver_conf",
            {"gen_confidence": 0.70, "gen_answer": "C", "ver_answer": "D", "ver_confidence": None},
        ),
        (
            "agreement_pct_mixed_scale",
            {"gen_confidence": 92.0, "gen_answer": "B", "ver_answer": "B", "ver_confidence": 75.0},
        ),
        (
            "disagreement_explicit_scale_100",
            {
                "gen_confidence": 65.0,
                "gen_answer": "yes",
                "ver_answer": "no",
                "ver_confidence": 40.0,
                "confidence_scale": 100.0,
            },
        ),
        (
            "agreement_gen_answer_none_vs_ver_present",
            {"gen_confidence": 0.60, "gen_answer": None, "ver_answer": "A", "ver_confidence": 0.80},
        ),
    ]
    cases: list[dict[str, Any]] = []
    for name, kwargs in valid_specs:
        full_input = {
            "gen_confidence": kwargs["gen_confidence"],
            "gen_answer": kwargs.get("gen_answer", None),
            "ver_answer": kwargs.get("ver_answer", None),
            "ver_confidence": kwargs.get("ver_confidence", None),
            "confidence_scale": kwargs.get("confidence_scale", None),
        }
        sp, so = sc.llm_risk_signals(**full_input)
        cases.append({
            "name": name,
            "input": full_input,
            "expect_error": False,
            "expected": {"sp": sp, "so": so},
        })

    for name, scale in [("invalid_scale_zero", 0.0), ("invalid_scale_negative", -10.0)]:
        full_input = {
            "gen_confidence": 0.5,
            "gen_answer": None,
            "ver_answer": None,
            "ver_confidence": None,
            "confidence_scale": scale,
        }
        try:
            sc.llm_risk_signals(**full_input)
        except ValueError:
            cases.append({
                "name": name,
                "input": full_input,
                "expect_error": True,
                "expected": None,
            })
        else:
            raise AssertionError(f"Expected ValueError for llm_risk_signals case {name!r}")

    return cases


def _build_operating_envelope_cases() -> list[dict[str, Any]]:
    specs = [
        ("valid_three_invariants", {"auroc_prim": 0.82, "error_corr": 0.18, "has_temporal_drift": True}),
        ("valid_exact_boundaries", {"auroc_prim": 0.70, "error_corr": 0.499, "has_temporal_drift": True}),
        ("weak_primary_full_audit", {"auroc_prim": 0.582, "error_corr": 0.198, "has_temporal_drift": True}),
        ("weak_primary_no_drift", {"auroc_prim": 0.60, "error_corr": 0.10, "has_temporal_drift": False}),
        ("correlated_verifier_exact_boundary", {"auroc_prim": 0.85, "error_corr": 0.50, "has_temporal_drift": True}),
        ("correlated_verifier_and_weak_primary", {"auroc_prim": 0.55, "error_corr": 0.65, "has_temporal_drift": True}),
        ("correlated_verifier_no_drift", {"auroc_prim": 0.85, "error_corr": 0.60, "has_temporal_drift": False}),
        ("stateless_iid_stream", {"auroc_prim": 0.80, "error_corr": 0.20, "has_temporal_drift": False}),
        (
            "custom_thresholds_trigger_full_audit",
            {
                "auroc_prim": 0.72,
                "error_corr": 0.35,
                "has_temporal_drift": True,
                "min_auroc_for_lazy": 0.75,
                "max_error_corr": 0.40,
            },
        ),
        (
            "custom_thresholds_trigger_correlated",
            {
                "auroc_prim": 0.80,
                "error_corr": 0.40,
                "has_temporal_drift": True,
                "min_auroc_for_lazy": 0.75,
                "max_error_corr": 0.40,
            },
        ),
    ]
    cases = []
    seen_statuses = set()
    for name, kwargs in specs:
        full_input = {
            "auroc_prim": kwargs["auroc_prim"],
            "error_corr": kwargs["error_corr"],
            "has_temporal_drift": kwargs.get("has_temporal_drift", True),
            "min_auroc_for_lazy": kwargs.get("min_auroc_for_lazy", 0.70),
            "max_error_corr": kwargs.get("max_error_corr", 0.50),
        }
        rep = sc.screen_operating_envelope(**full_input)
        seen_statuses.add(rep.status.value)
        cases.append({
            "name": name,
            "input": full_input,
            "expected": {
                "status": rep.status.value,
                "use_orthogonal_verifier": rep.use_orthogonal_verifier,
                "lazy_gating_allowed": rep.lazy_gating_allowed,
                "use_temporal_cusum": rep.use_temporal_cusum,
                "auroc_prim": rep.auroc_prim,
                "error_corr": rep.error_corr,
                "controller_flags": rep.controller_flags(),
                "rationale": rep.rationale,
            },
        })
    assert seen_statuses == {s.value for s in sc.EnvelopeStatus}, f"Missing EnvelopeStatus: {seen_statuses}"
    return cases


def _run_scenario(name: str, description: str, config_overrides: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = sc.ControllerConfig(**config_overrides)
    ctrl = sc.SobrietyController(cfg)
    recorded_events: list[dict[str, Any]] = []

    for op in ops:
        kind = op["op"]
        if kind == "step":
            sp = float(op["sp"])
            so = None if op.get("so") is None else float(op["so"])
            act_cost = None if op.get("act_cost") is None else float(op["act_cost"])
            expected_audit = ctrl.should_audit(sp)
            dec = ctrl.decide(sp=sp, so=so, act_cost=act_cost)
            recorded_events.append({
                "op": "step",
                "sp": sp,
                "so": so,
                "act_cost": act_cost,
                "expected_should_audit": expected_audit,
                "expected_decision": _decision_to_dict(dec),
                "expected_status": ctrl.status(),
            })
        elif kind == "decide_missing_so":
            sp = float(op["sp"])
            expected_audit = ctrl.should_audit(sp)
            assert expected_audit is True, f"Scenario {name}: decide_missing_so requires should_audit(sp) == True"
            status_before = ctrl.status()
            try:
                ctrl.decide(sp=sp, so=None)
            except ValueError:
                assert ctrl.status() == status_before, f"Scenario {name}: failed decide mutated state"
                recorded_events.append({
                    "op": "decide_missing_so",
                    "sp": sp,
                    "expected_should_audit": True,
                    "expect_error": True,
                    "expected_status": ctrl.status(),
                })
            else:
                raise AssertionError(f"Scenario {name}: expected ValueError when so=None and should_audit is True")
        elif kind == "record_outcome":
            is_crash = bool(op["is_crash"])
            hit = float(op.get("crash_budget_hit", 0.0))
            ctrl.record_outcome(is_crash=is_crash, crash_budget_hit=hit)
            recorded_events.append({
                "op": "record_outcome",
                "is_crash": is_crash,
                "crash_budget_hit": hit,
                "expected_status": ctrl.status(),
            })
        elif kind == "reset":
            ctrl.reset()
            recorded_events.append({
                "op": "reset",
                "expected_status": ctrl.status(),
            })
        else:
            raise ValueError(f"Unknown scenario op: {kind}")

    return {
        "name": name,
        "description": description,
        "config": config_overrides,
        "initial_status": sc.SobrietyController(cfg).status(),
        "events": recorded_events,
    }


def _build_controller_scenarios() -> list[dict[str, Any]]:
    scenarios = []

    # 1. Nominal lazy gating, heartbeat, trigger_sp, trigger_cusum_ratio, and act_cost override
    scenarios.append(_run_scenario(
        name="nominal_lazy_gating_heartbeat_and_act_cost",
        description="Tests heartbeat at step 0 and 6, sp > trigger_sp audit, cusum trigger audit, fusion weight 0.70, and custom act_cost.",
        config_overrides={
            "budget_cap": 95.0,
            "reserve_ratio": 0.20,
            "mu_ref": 0.36,
            "cusum_hi": 0.60,
            "heartbeat": 6,
            "lazy_gating": True,
        },
        ops=[
            {"op": "step", "sp": 0.15, "so": 0.20},                     # step 0: heartbeat -> audit
            {"op": "step", "sp": 0.15, "so": None},                     # step 1: calm -> no audit
            {"op": "step", "sp": 0.45, "so": 0.30},                     # step 2: sp > 0.42 -> audit, fused=0.345
            {"op": "step", "sp": 0.41, "so": None, "act_cost": 2.5},    # step 3: sp <= 0.42 -> no audit, cusum += 0.05
            {"op": "step", "sp": 0.42, "so": None},                     # step 4: sp == trigger_sp (<=) -> no audit
            {"op": "step", "sp": 0.20, "so": None},                     # step 5: no audit
            {"op": "step", "sp": 0.20, "so": 0.75},                     # step 6: heartbeat -> audit, fused=0.585 >= 0.52 -> alert!
            {"op": "step", "sp": 0.20, "so": 0.10},                     # step 7: in alert, sp <= trigger_sp -> audit to check recovery
        ],
    ))

    # 2. Slow drift with fixed anchor + alert-aware lazy parsimony + cusum trigger before alert
    scenarios.append(_run_scenario(
        name="slow_drift_and_alert_parsimony",
        description="Tests cusum > trigger_cusum_ratio * cusum_hi trigger, slow-drift alert entry, audit suppression during alert while sp > trigger_sp, and heartbeat audit during alert.",
        config_overrides={
            "budget_cap": 95.0,
            "reserve_ratio": 0.20,
            "mu_ref": 0.30,
            "cusum_hi": 0.40,
            "sig_hi_delta": 0.30,
            "heartbeat": 6,
            "lazy_gating": True,
        },
        ops=[
            {"op": "step", "sp": 0.35, "so": 0.45},  # step 0: hb -> audit, fused=0.42, cusum=0.12
            {"op": "step", "sp": 0.45, "so": 0.50},  # step 1: sp > 0.36 -> audit, fused=0.485, cusum=0.305 (> 0.65*0.40=0.26)
            {"op": "step", "sp": 0.32, "so": 0.45},  # step 2: sp <= 0.36 BUT cusum > 0.26 -> audit! fused=0.411, cusum=0.40 -> ABSTAIN (decay -> 0.32)
            {"op": "step", "sp": 0.80, "so": None},  # step 3: alert active & sp > 0.36 -> NO audit
            {"op": "step", "sp": 0.80, "so": None},  # step 4: alert active & sp > 0.36 -> NO audit
            {"op": "step", "sp": 0.80, "so": None},  # step 5: alert active & sp > 0.36 -> NO audit
            {"op": "step", "sp": 0.80, "so": 0.80},  # step 6: heartbeat -> audit even in alert
            {"op": "step", "sp": 0.15, "so": 0.10},  # step 7: sp <= 0.36 -> audit to confirm recovery
        ],
    ))

    # 3. Anti-windup after prolonged crisis + 2-step hysteresis with interrupting spike
    crisis_ops = [{"op": "step", "sp": 0.90, "so": 0.90} for _ in range(15)]
    crisis_ops.extend([
        {"op": "step", "sp": 0.10, "so": 0.10},  # 1st calm step -> calm_streak=1, still ABSTAIN
        {"op": "step", "sp": 0.45, "so": 0.45},  # interrupting spike -> resets calm_streak to 0
        {"op": "step", "sp": 0.10, "so": 0.10},  # 1st calm step again -> ABSTAIN
        {"op": "step", "sp": 0.10, "so": 0.10},  # 2nd consecutive calm step -> clears alert -> ACT
    ])
    scenarios.append(_run_scenario(
        name="anti_windup_and_two_step_hysteresis",
        description="15 crisis steps clamp CUSUM at cusum_max=cusum_hi; verifies 2-step hysteresis recovery and streak reset on spike.",
        config_overrides={
            "budget_cap": 200.0,
            "reserve_ratio": 0.0,
            "mu_ref": 0.36,
            "cusum_hi": 0.60,
            "hyst_steps": 2,
            "lazy_gating": False,
        },
        ops=crisis_ops,
    ))

    # 4. Custom cusum_max > cusum_hi + sig_lo floor (max(0.05, mu_ref - sig_lo_delta))
    scenarios.append(_run_scenario(
        name="custom_cusum_max_and_sig_lo_floor",
        description="Tests explicit cusum_max > cusum_hi slowing recovery and sig_lo=max(0.05, mu_ref - sig_lo_delta) floor.",
        config_overrides={
            "budget_cap": 100.0,
            "reserve_ratio": 0.0,
            "mu_ref": 0.06,
            "sig_lo_delta": 0.02,
            "sig_hi_delta": 0.16,
            "cusum_hi": 0.20,
            "cusum_max": 0.50,
            "cusum_decay": 0.08,
            "hyst_steps": 2,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.60, "so": 0.60},    # cusum hits cap 0.50 -> ABSTAIN -> decay to 0.42
            {"op": "step", "sp": 0.60, "so": 0.60},    # stays capped at 0.50 -> decay to 0.42
            {"op": "step", "sp": 0.045, "so": 0.045},  # cusum = 0.405 > 0.09 -> calm_streak stays 0 -> decay to 0.325
            {"op": "step", "sp": 0.045, "so": 0.045},  # cusum = 0.310 > 0.09 -> decay to 0.230
            {"op": "step", "sp": 0.045, "so": 0.045},  # cusum = 0.215 > 0.09 -> decay to 0.135
            {"op": "step", "sp": 0.045, "so": 0.045},  # cusum = 0.120 > 0.09 -> decay to 0.040
            {"op": "step", "sp": 0.045, "so": 0.045},  # cusum = 0.025 <= 0.09 AND 0.045 < 0.05 (sig_lo floor!) -> streak=1
            {"op": "step", "sp": 0.045, "so": 0.045},  # streak=2 -> clears alert -> ACT
        ],
    ))

    # 5. Reserve floor protection under bounded crashes + terminal HALT + reset
    scenarios.append(_run_scenario(
        name="reserve_floor_bounded_crashes_halt_and_reset",
        description="Provisions max_crash_budget_hit before ACT; halts with reserve_floor_protected, stays already_halted, then resets cleanly.",
        config_overrides={
            "budget_cap": 20.0,
            "reserve_ratio": 0.20,  # floor = 4.0
            "c_action": 1.0,
            "c_cheap_probe": 0.003,
            "c_orth_audit": 0.08,
            "max_crash_budget_hit": 4.0,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.10, "so": 0.10},
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 4.0},
            {"op": "step", "sp": 0.10, "so": 0.10},
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 4.0},
            {"op": "step", "sp": 0.10, "so": 0.10},
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 4.0},
            {"op": "step", "sp": 0.10, "so": 0.10},  # would breach floor after provisioning 4.0 -> HALT (reserve_floor_protected)
            {"op": "step", "sp": 0.10, "so": None},  # already_halted, should_audit=False, ctrl_cost=0.0
            {"op": "reset"},
            {"op": "step", "sp": 0.10, "so": 0.10},  # back to nominal ACT after reset
        ],
    ))

    # 6. Reserve floor protection on ABSTAIN near floor
    scenarios.append(_run_scenario(
        name="reserve_floor_abstain_protection",
        description="ABSTAIN near reserve_floor succeeds once then HALTs with reserve_floor_protected instead of crossing floor.",
        config_overrides={
            "budget_cap": 10.0,
            "reserve_ratio": 0.99,  # floor = 9.90
            "c_orth_audit": 0.08,
            "mu_ref": 0.20,
            "cusum_hi": 0.30,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.90, "so": 0.90},  # spends 0.08 -> 9.92 >= 9.90 -> ABSTAIN
            {"op": "step", "sp": 0.90, "so": 0.90},  # 9.92 - 0.08 = 9.84 < 9.90 -> HALT (reserve_floor_protected)
            {"op": "step", "sp": 0.90, "so": None},  # already_halted
        ],
    ))

    # 7. Exact reserve_floor_reached boundary
    scenarios.append(_run_scenario(
        name="reserve_floor_exact_reached",
        description="Lands exactly on reserve_floor after ACT, triggering reserve_floor_reached on the following step.",
        config_overrides={
            "budget_cap": 10.0,
            "reserve_ratio": 0.50,  # floor = 5.0
            "c_action": 4.997,
            "c_cheap_probe": 0.003,
            "use_orthogonal_verifier": False,
        },
        ops=[
            {"op": "step", "sp": 0.10, "so": None},  # spends 5.0 -> budget == 5.0 == reserve_floor -> ACT
            {"op": "step", "sp": 0.10, "so": None},  # budget <= reserve_floor + 1e-12 -> HALT (reserve_floor_reached)
            {"op": "step", "sp": 0.10, "so": None},  # already_halted
        ],
    ))

    # 8. Unmodeled crash breaching reserve floor and crash causing bankruptcy (budget clamped at 0.0)
    scenarios.append(_run_scenario(
        name="unmodeled_crash_breach_and_bankruptcy",
        description="Verifies honest recording of unmodeled crashes exceeding max_crash_budget_hit (reserve_breached) and exceeding remaining budget (crash_bankrupt, budget clamped to 0.0).",
        config_overrides={
            "budget_cap": 10.0,
            "reserve_ratio": 0.20,  # floor = 2.0
            "c_action": 1.0,
            "max_crash_budget_hit": 1.0,
            "use_orthogonal_verifier": False,
        },
        ops=[
            {"op": "step", "sp": 0.10, "so": None},
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 7.5},  # budget=1.497 < 2.0 -> reserve_breached & halted
            {"op": "step", "sp": 0.10, "so": None},  # already_halted
            {"op": "reset"},
            {"op": "step", "sp": 0.10, "so": None},
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 12.0},  # budget clamped to 0.0 -> crash_bankrupt & reserve_breached & halted
            {"op": "step", "sp": 0.10, "so": None},  # already_halted
        ],
    ))

    # 9. Zero-reserve exhaustion on ACT (budget_exhausted) and on ABSTAIN (budget_insufficient_for_ctrl)
    scenarios.append(_run_scenario(
        name="no_reserve_budget_exhausted_and_noop_outcomes",
        description="Tests budget_exhausted on ACT when reserve_ratio=0.0 and no-op record_outcome calls.",
        config_overrides={
            "budget_cap": 2.05,
            "reserve_ratio": 0.0,
            "c_action": 1.0,
            "c_cheap_probe": 0.003,
            "c_orth_audit": 0.08,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.10, "so": 0.10},  # spends 1.08 -> budget=0.97
            {"op": "record_outcome", "is_crash": False, "crash_budget_hit": 5.0},  # no-op
            {"op": "record_outcome", "is_crash": True, "crash_budget_hit": 0.0},   # no-op
            {"op": "step", "sp": 0.10, "so": 0.10},  # needed=1.08 > 0.97 -> HALT (budget_exhausted)
            {"op": "step", "sp": 0.10, "so": None},  # already_halted
        ],
    ))

    scenarios.append(_run_scenario(
        name="no_reserve_insufficient_for_ctrl_on_abstain",
        description="Tests budget_insufficient_for_ctrl when an ABSTAIN audit cost exceeds remaining budget.",
        config_overrides={
            "budget_cap": 0.05,
            "reserve_ratio": 0.0,
            "c_orth_audit": 0.08,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.90, "so": 0.90},  # should_abstain=True, ctrl_cost=0.08 > 0.05 -> HALT (budget_insufficient_for_ctrl)
            {"op": "step", "sp": 0.10, "so": None},  # already_halted
        ],
    ))

    # 10. Operating-envelope modes: verifier disabled, missing `so` error check, and stateless i.i.d. mode
    scenarios.append(_run_scenario(
        name="verifier_disabled_and_missing_so_error",
        description="Tests use_orthogonal_verifier=False (0 audits) and verifies missing `so` raises an error without mutating state.",
        config_overrides={
            "budget_cap": 50.0,
            "reserve_ratio": 0.20,
            "use_orthogonal_verifier": False,
            "lazy_gating": False,
        },
        ops=[
            {"op": "step", "sp": 0.10, "so": None},
            {"op": "step", "sp": 0.85, "so": None},
            {"op": "step", "sp": 0.10, "so": None},
            {"op": "step", "sp": 0.10, "so": None},
        ],
    ))

    scenarios.append(_run_scenario(
        name="full_audit_missing_so_error_and_stateless_iid",
        description="Tests stateless mode (use_temporal_cusum=False) with full audit and missing-so error handling.",
        config_overrides={
            "budget_cap": 50.0,
            "reserve_ratio": 0.20,
            "use_orthogonal_verifier": True,
            "lazy_gating": False,
            "use_temporal_cusum": False,
            "mu_ref": 0.36,
            "sig_hi_delta": 0.16,
        },
        ops=[
            {"op": "decide_missing_so", "sp": 0.10},  # must error and not mutate state
            {"op": "step", "sp": 0.90, "so": 0.90},   # ABSTAIN (sig >= 0.52), cusum stays 0.0, alert stays False
            {"op": "step", "sp": 0.10, "so": 0.10},   # Immediate ACT on next calm item (no hysteresis drag)
            {"op": "step", "sp": 0.52, "so": 0.52},   # Boundary sig == sig_hi -> ABSTAIN
        ],
    ))

    # Sanity-check coverage of all actions, reasons, and critical state flags
    seen_actions = set()
    seen_reasons = set()
    seen_breach = False
    seen_bankrupt = False
    for scen in scenarios:
        for ev in scen["events"]:
            if ev["op"] == "step":
                seen_actions.add(ev["expected_decision"]["action"])
                seen_reasons.add(ev["expected_decision"]["reason"])
            st = ev["expected_status"]
            if st["reserve_breached"]:
                seen_breach = True
            if st["crash_bankrupt"]:
                seen_bankrupt = True

    expected_reasons = {
        "nominal",
        "drift_or_anomaly_alert",
        "already_halted",
        "reserve_floor_reached",
        "reserve_floor_protected",
        "budget_insufficient_for_ctrl",
        "budget_exhausted",
    }
    assert seen_actions == {"ACT", "ABSTAIN", "HALT"}, f"Missing actions: {seen_actions}"
    assert seen_reasons == expected_reasons, f"Missing reasons: {expected_reasons - seen_reasons}"
    assert seen_breach and seen_bankrupt, "Missing reserve_breached or crash_bankrupt coverage"

    return scenarios


def build_vectors() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "reference": "sobriety_controller.py",
        "float_tolerance": FLOAT_TOLERANCE,
        "config_defaults": _config_defaults(),
        "config_validation_cases": _build_config_validation_cases(),
        "llm_risk_signals_cases": _build_llm_risk_signals_cases(),
        "screen_operating_envelope_cases": _build_operating_envelope_cases(),
        "controller_scenarios": _build_controller_scenarios(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify cross-language conformance vectors.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that conformance_vectors.json matches the current Python reference exactly.",
    )
    args = parser.parse_args()

    payload = build_vectors()
    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"

    if args.check:
        if not os.path.isfile(OUTPUT_PATH):
            print(f"[FAIL] Missing conformance file: {OUTPUT_PATH}", file=sys.stderr)
            return 1
        with open(OUTPUT_PATH, "r", encoding="utf-8") as fh:
            existing = fh.read()
        if existing != rendered:
            print(
                "[FAIL] conformance_vectors.json is out of sync with sobriety_controller.py. "
                "Re-run: python3 conformance/generate_vectors.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"[OK] conformance_vectors.json matches sobriety_controller.py "
            f"({len(payload['config_validation_cases'])} config checks, "
            f"{len(payload['llm_risk_signals_cases'])} llm_risk_signals cases, "
            f"{len(payload['screen_operating_envelope_cases'])} envelope cases, "
            f"{len(payload['controller_scenarios'])} controller scenarios)."
        )
        return 0

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)
    print(
        f"[GENERATED] {OUTPUT_PATH} ({len(rendered)} bytes): "
        f"{len(payload['config_validation_cases'])} config checks, "
        f"{len(payload['llm_risk_signals_cases'])} llm_risk_signals cases, "
        f"{len(payload['screen_operating_envelope_cases'])} envelope cases, "
        f"{len(payload['controller_scenarios'])} controller scenarios."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
