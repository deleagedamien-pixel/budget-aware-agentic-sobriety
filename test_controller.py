#!/usr/bin/env python3
"""
test_controller.py
Zero-dependency unit test suite (Python unittest) verifying core invariants,
developer helpers, standalone example, and adversarial edge cases.
"""

import unittest

from sobriety_controller import (
    Action,
    ControllerConfig,
    EnvelopeStatus,
    SobrietyController,
    calibrate_controller,
    causal_expanding_std,
    causal_rolling_std,
    llm_risk_signals,
    screen_operating_envelope,
)
from benchmarks import run_synthetic_suite
import example_agent


class TestSobrietyController(unittest.TestCase):
    def test_non_negative_budget_and_clean_halt(self) -> None:
        cfg = ControllerConfig(budget_cap=10.0, reserve_ratio=0.0, c_action=1.0, lazy_gating=False)
        ctrl = SobrietyController(cfg)
        for _ in range(30):
            dec = ctrl.decide(sp=0.10, so=0.10)
            self.assertGreaterEqual(ctrl.budget, 0.0)
            if dec.action == Action.ACT:
                ctrl.record_outcome(is_crash=True, crash_budget_hit=4.5)
                self.assertGreaterEqual(ctrl.budget, 0.0)
        self.assertTrue(ctrl.halted)
        dec_after = ctrl.decide(sp=0.10, so=0.10)
        self.assertEqual(dec_after.action, Action.HALT)
        self.assertFalse(dec_after.reliable)
        self.assertEqual(dec_after.ctrl_cost, 0.0)
        ctrl.reset()
        self.assertFalse(ctrl.halted)
        self.assertEqual(ctrl.budget, cfg.budget_cap)

    def test_reserve_floor_guaranteed_under_crashes_and_abstain(self) -> None:
        """Adversarial test: bounded crashes AND ABSTAIN audits must NEVER breach reserve_floor."""
        cfg = ControllerConfig(
            budget_cap=95.0,
            reserve_ratio=0.20,
            c_action=1.0,
            c_orth_audit=0.08,
            max_crash_budget_hit=4.0,
            mu_ref=0.36,
            cusum_hi=0.60,
        )
        ctrl = SobrietyController(cfg)
        halted_seen = False
        for _ in range(40):
            sp = 0.10
            so = 0.10 if ctrl.should_audit(sp) else None
            dec = ctrl.decide(sp, so)
            self.assertGreaterEqual(ctrl.budget, cfg.reserve_floor - 1e-9)
            if dec.action == Action.ACT:
                ctrl.record_outcome(is_crash=True, crash_budget_hit=4.0)
                self.assertGreaterEqual(ctrl.budget, cfg.reserve_floor - 1e-9)
            elif dec.action == Action.HALT:
                halted_seen = True
                self.assertFalse(dec.reliable)
        self.assertTrue(halted_seen)
        self.assertTrue(ctrl.status()["reserve_intact"])
        self.assertFalse(ctrl.reserve_breached)

        cfg_abstain = ControllerConfig(
            budget_cap=10.0,
            reserve_ratio=0.99,
            c_orth_audit=0.08,
            mu_ref=0.20,
            cusum_hi=0.30,
            lazy_gating=False,
        )
        ctrl_ab = SobrietyController(cfg_abstain)
        d1 = ctrl_ab.decide(0.90, 0.90)
        self.assertEqual(d1.action, Action.ABSTAIN)
        self.assertGreaterEqual(ctrl_ab.budget, cfg_abstain.reserve_floor - 1e-9)
        d2 = ctrl_ab.decide(0.90, 0.90)
        self.assertEqual(d2.action, Action.HALT)
        self.assertEqual(d2.ctrl_cost, 0.0)
        self.assertGreaterEqual(ctrl_ab.budget, cfg_abstain.reserve_floor - 1e-9)

    def test_unmodeled_crash_flags_reserve_breach_honestly(self) -> None:
        cfg = ControllerConfig(budget_cap=25.0, reserve_ratio=0.20, max_crash_budget_hit=1.0)
        ctrl = SobrietyController(cfg)
        while not ctrl.halted:
            sp = 0.10
            so = 0.10 if ctrl.should_audit(sp) else None
            dec = ctrl.decide(sp, so)
            if dec.action == Action.ACT and ctrl.budget < 8.0:
                ctrl.record_outcome(is_crash=True, crash_budget_hit=5.0)
                break
        self.assertTrue(ctrl.reserve_breached)
        self.assertTrue(ctrl.halted)

    def test_cusum_anti_windup_recovery_after_prolonged_crisis(self) -> None:
        cfg = ControllerConfig(
            budget_cap=200.0,
            reserve_ratio=0.0,
            mu_ref=0.36,
            cusum_hi=0.60,
            hyst_steps=2,
            lazy_gating=False,
        )
        ctrl = SobrietyController(cfg)
        for _ in range(30):
            dec = ctrl.decide(0.90, 0.90)
            self.assertEqual(dec.action, Action.ABSTAIN)
            self.assertLessEqual(ctrl.cusum, cfg.effective_cusum_max + 1e-12)

        d1 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d1.action, Action.ABSTAIN)
        d2 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d2.action, Action.ACT)
        self.assertTrue(d2.reliable)

    def test_two_step_hysteresis_no_chatter_without_state_cheating(self) -> None:
        cfg = ControllerConfig(
            budget_cap=200.0,
            reserve_ratio=0.0,
            mu_ref=0.36,
            cusum_hi=0.60,
            hyst_steps=2,
            lazy_gating=False,
        )
        ctrl = SobrietyController(cfg)
        d0 = ctrl.decide(0.90, 0.90)
        self.assertEqual(d0.action, Action.ABSTAIN)

        d1 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d1.action, Action.ABSTAIN)
        self.assertEqual(ctrl.calm_streak, 1)

        d_mid = ctrl.decide(0.45, 0.45)
        self.assertEqual(d_mid.action, Action.ABSTAIN)
        self.assertEqual(ctrl.calm_streak, 0)

        d_c1 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d_c1.action, Action.ABSTAIN)
        d_c2 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d_c2.action, Action.ACT)
        self.assertTrue(d_c2.reliable)

    def test_lazy_gating_alert_parsimony(self) -> None:
        cfg = ControllerConfig(
            budget_cap=95.0,
            reserve_ratio=0.20,
            mu_ref=0.30,
            cusum_hi=0.40,
            heartbeat=6,
            lazy_gating=True,
        )
        ctrl = SobrietyController(cfg)
        d0 = ctrl.decide(sp=0.80, so=0.80)
        self.assertEqual(d0.action, Action.ABSTAIN)
        self.assertTrue(ctrl.alert_active)

        for _ in range(1, 6):
            self.assertFalse(ctrl.should_audit(0.80))
            d = ctrl.decide(sp=0.80, so=None)
            self.assertEqual(d.action, Action.ABSTAIN)
            self.assertFalse(d.did_audit)

        self.assertTrue(ctrl.should_audit(0.80))
        d6 = ctrl.decide(sp=0.80, so=0.80)
        self.assertTrue(d6.did_audit)
        self.assertTrue(ctrl.should_audit(0.15))

    def test_fixed_anchor_catches_slow_drift(self) -> None:
        cfg = ControllerConfig(budget_cap=95.0, reserve_ratio=0.20, mu_ref=0.32, cusum_hi=0.50)
        ctrl = SobrietyController(cfg)
        first_abstain_step = None
        for t in range(100):
            val = 0.15 + 0.65 * (t / 100.0)
            so = val if ctrl.should_audit(val) else None
            dec = ctrl.decide(val, so)
            if dec.action == Action.ABSTAIN and first_abstain_step is None:
                first_abstain_step = t
        self.assertIsNotNone(first_abstain_step)
        self.assertLess(first_abstain_step, 55)

    def test_zero_future_leakage_normalizers(self) -> None:
        series = [((i * 17) % 11) * 0.1 - 0.5 for i in range(120)]
        mid = 60
        cal_end = 48
        mutated = list(series)
        for i in range(mid, len(mutated)):
            mutated[i] = 99999.0

        self.assertEqual(
            causal_rolling_std(series, w=12, cal_end=cal_end)[:mid],
            causal_rolling_std(mutated, w=12, cal_end=cal_end)[:mid],
        )
        self.assertEqual(
            causal_expanding_std(series, min_periods=12, cal_end=cal_end)[:mid],
            causal_expanding_std(mutated, min_periods=12, cal_end=cal_end)[:mid],
        )

    def test_operating_envelope_screening_and_wiring(self) -> None:
        r_corr = screen_operating_envelope(auroc_prim=0.80, error_corr=0.60, has_temporal_drift=True)
        self.assertEqual(r_corr.status, EnvelopeStatus.VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE)
        self.assertFalse(r_corr.use_orthogonal_verifier)
        self.assertFalse(r_corr.lazy_gating_allowed)

        cfg_corr = ControllerConfig(budget_cap=50.0, **r_corr.controller_flags())
        ctrl_corr = SobrietyController(cfg_corr)
        for sp in [0.10, 0.85, 0.90, 0.10, 0.10, 0.10, 0.95]:
            self.assertFalse(ctrl_corr.should_audit(sp))
            dec = ctrl_corr.decide(sp=sp, so=None)
            self.assertFalse(dec.did_audit)
        self.assertEqual(ctrl_corr.audit_steps, 0)

        r_weak = screen_operating_envelope(auroc_prim=0.582, error_corr=0.198, has_temporal_drift=True)
        self.assertEqual(r_weak.status, EnvelopeStatus.USE_FULL_ORTHOGONAL_AUDIT)
        self.assertTrue(r_weak.use_orthogonal_verifier)
        self.assertFalse(r_weak.lazy_gating_allowed)

        r_iid = screen_operating_envelope(auroc_prim=0.80, error_corr=0.20, has_temporal_drift=False)
        self.assertEqual(r_iid.status, EnvelopeStatus.USE_STATELESS_SELECTIVE_PREDICTION)
        self.assertFalse(r_iid.use_temporal_cusum)
        ctrl_iid = SobrietyController(ControllerConfig(budget_cap=50.0, **r_iid.controller_flags()))
        self.assertEqual(ctrl_iid.decide(0.90, 0.90).action, Action.ABSTAIN)
        self.assertEqual(ctrl_iid.decide(0.10, 0.10).action, Action.ACT)

        r_ok = screen_operating_envelope(auroc_prim=0.82, error_corr=0.18, has_temporal_drift=True)
        self.assertEqual(r_ok.status, EnvelopeStatus.THREE_INVARIANTS_VALID)
        self.assertTrue(r_ok.use_orthogonal_verifier)
        self.assertTrue(r_ok.lazy_gating_allowed)
        self.assertTrue(r_ok.use_temporal_cusum)

    def test_llm_risk_signals_helper(self) -> None:
        # Primary only (no verifier invoked)
        sp1, so1 = llm_risk_signals(0.85)
        self.assertAlmostEqual(sp1, 0.15, places=6)
        self.assertIsNone(so1)

        # Percentage scale [0, 100] matches probability scale [0, 1]
        sp_pct, so_dis = llm_risk_signals(85.0, "A", "B", 90.0)
        sp_prob, so_dis2 = llm_risk_signals(0.85, "A", "B", 0.90)
        self.assertAlmostEqual(sp_pct, sp_prob, places=6)
        self.assertAlmostEqual(so_dis, 0.95, places=6)
        self.assertAlmostEqual(so_dis, so_dis2, places=6)

        # Agreement gives low orthogonal risk
        _, so_agree = llm_risk_signals(0.85, "A", "A", 0.90)
        self.assertAlmostEqual(so_agree, 0.05, places=6)

    def test_calibrate_controller_auto_wiring(self) -> None:
        # Case A: Correlated verifier -> calibration must disable orthogonal auditing automatically
        sp_a = [0.10] * 25 + [0.80] * 15
        so_a = [0.10] * 25 + [0.80] * 15
        crash_a = [False] * 25 + [True] * 15
        ver_ok_a = [True] * 25 + [False] * 15  # Perfectly correlated errors (rho = +1.0)
        res_a = calibrate_controller(sp_a, crash_a, s_orth=so_a, ver_correct=ver_ok_a)
        self.assertIsNotNone(res_a.envelope)
        self.assertFalse(res_a.config.use_orthogonal_verifier)
        self.assertFalse(res_a.config.lazy_gating)

        # Case B: Weak primary probe + strong independent verifier -> full orthogonal audit
        sp_b = [0.20] * 40  # Uninformative primary probe (AUROC = 0.50)
        so_b = [0.10] * 25 + [0.90] * 15
        crash_b = [False] * 25 + [True] * 15
        ver_ok_b = [True] * 40  # Independent strong verifier (rho = 0.0)
        res_b = calibrate_controller(sp_b, crash_b, s_orth=so_b, ver_correct=ver_ok_b)
        self.assertTrue(res_b.config.use_orthogonal_verifier)
        self.assertFalse(res_b.config.lazy_gating)

    def test_example_agent_end_to_end(self) -> None:
        summary = example_agent.run_demo(verbose=False)
        self.assertGreater(summary["counts"][Action.ACT], 0)
        self.assertGreater(summary["counts"][Action.ABSTAIN], 0)
        self.assertGreater(summary["counts"][Action.HALT], 0)
        self.assertTrue(summary["reserve_intact"])
        self.assertGreaterEqual(summary["final_budget"], summary["reserve_floor"] - 1e-9)
        self.assertLess(summary["audit_rate"], 0.50)
        self.assertTrue(summary["reset_ok"])

    def test_synthetic_benchmark_determinism_and_invariants(self) -> None:
        run1 = run_synthetic_suite(cal_n=4, test_n=5, verbose=False)
        run2 = run_synthetic_suite(cal_n=4, test_n=5, verbose=False)
        self.assertEqual(run1["params"], run2["params"])
        self.assertEqual(run1["stats"], run2["stats"])
        self.assertGreaterEqual(run1["min_budget"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
