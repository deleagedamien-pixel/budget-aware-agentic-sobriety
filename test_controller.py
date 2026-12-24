#!/usr/bin/env python3
"""
test_controller.py
Zero-dependency unit test suite (Python unittest) verifying core invariants:
  1. Strict non-negative budget under extreme crashes
  2. Sanctuarized 80/20 reserve floor protection (Action.HALT, reliable=False)
  3. Alert-aware lazy gating parsimony (Iteration 1b fix)
  4. Two-step hysteresis recovery without chatter
  5. Fixed-anchor slow-drift capture
  6. Strict zero future leakage on causal rolling & expanding normalizers
  7. Empirical operating-envelope pre-screening (AUROC / rho / drift)
  8. Bit-for-bit determinism and accounting invariants on synthetic benchmark
"""

import unittest

from sobriety_controller import (
    Action,
    ControllerConfig,
    EnvelopeStatus,
    SobrietyController,
    causal_expanding_std,
    causal_rolling_std,
    screen_operating_envelope,
)
from benchmarks import run_synthetic_suite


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

    def test_reserve_floor_sanctuarized(self) -> None:
        cfg = ControllerConfig(budget_cap=50.0, reserve_ratio=0.20, c_action=1.0, mu_ref=0.40)
        ctrl = SobrietyController(cfg)
        halted_seen = False
        for _ in range(60):
            sp = 0.10
            so = 0.10 if ctrl.should_audit(sp) else None
            dec = ctrl.decide(sp, so)
            self.assertGreaterEqual(ctrl.budget, cfg.reserve_floor - 1e-9)
            if dec.action == Action.HALT:
                halted_seen = True
                self.assertFalse(dec.reliable)
        self.assertTrue(halted_seen)
        self.assertTrue(ctrl.status()["reserve_intact"])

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
        # Step 0 triggers audit (heartbeat=0) and enters alert immediately on high risk
        d0 = ctrl.decide(sp=0.80, so=0.80)
        self.assertEqual(d0.action, Action.ABSTAIN)
        self.assertTrue(ctrl.alert_active)

        # Steps 1..5 with sp still high (0.80 > trigger_sp): MUST NOT burn orthogonal audits
        for _ in range(1, 6):
            self.assertFalse(ctrl.should_audit(0.80))
            d = ctrl.decide(sp=0.80, so=None)
            self.assertEqual(d.action, Action.ABSTAIN)
            self.assertFalse(d.did_audit)

        # Step 6 is heartbeat -> MUST audit even while sp is high
        self.assertTrue(ctrl.should_audit(0.80))
        d6 = ctrl.decide(sp=0.80, so=0.80)
        self.assertTrue(d6.did_audit)

        # Step 7: sp drops below trigger_sp -> MUST audit to verify recovery
        self.assertTrue(ctrl.should_audit(0.15))

    def test_two_step_hysteresis_no_chatter(self) -> None:
        cfg = ControllerConfig(
            budget_cap=95.0,
            reserve_ratio=0.20,
            mu_ref=0.30,
            cusum_hi=0.30,
            hyst_steps=2,
            lazy_gating=False,
        )
        ctrl = SobrietyController(cfg)
        # Trigger alert
        d = ctrl.decide(0.70, 0.70)
        self.assertEqual(d.action, Action.ABSTAIN)
        # Let CUSUM decay to calm zone via a few calm steps, then verify 2 consecutive calm steps required
        # First force cusum low while remaining in alert
        ctrl.cusum = 0.05
        ctrl.alert_active = True
        ctrl.calm_streak = 0

        # 1st calm step: must stay ABSTAIN (streak=1 < 2)
        d1 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d1.action, Action.ABSTAIN)
        self.assertEqual(ctrl.calm_streak, 1)

        # Interrupting spike resets streak to 0
        d_mid = ctrl.decide(0.32, 0.32)
        self.assertEqual(d_mid.action, Action.ABSTAIN)
        self.assertEqual(ctrl.calm_streak, 0)

        # Two consecutive calm steps clear alert
        ctrl.cusum = 0.02
        d_c1 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d_c1.action, Action.ABSTAIN)
        d_c2 = ctrl.decide(0.10, 0.10)
        self.assertEqual(d_c2.action, Action.ACT)
        self.assertTrue(d_c2.reliable)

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

        r_orig = causal_rolling_std(series, w=12, cal_end=cal_end)[:mid]
        r_mut = causal_rolling_std(mutated, w=12, cal_end=cal_end)[:mid]
        self.assertEqual(r_orig, r_mut)

        e_orig = causal_expanding_std(series, min_periods=12, cal_end=cal_end)[:mid]
        e_mut = causal_expanding_std(mutated, min_periods=12, cal_end=cal_end)[:mid]
        self.assertEqual(e_orig, e_mut)

    def test_operating_envelope_screening(self) -> None:
        r_weak = screen_operating_envelope(auroc_prim=0.582, error_corr=0.198, has_temporal_drift=True)
        self.assertEqual(r_weak.status, EnvelopeStatus.USE_FULL_ORTHOGONAL_AUDIT)
        self.assertFalse(r_weak.lazy_gating_allowed)

        r_corr = screen_operating_envelope(auroc_prim=0.798, error_corr=0.599, has_temporal_drift=True)
        self.assertEqual(r_corr.status, EnvelopeStatus.VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE)
        self.assertFalse(r_corr.orthogonal_verifier_useful)

        r_iid = screen_operating_envelope(auroc_prim=0.80, error_corr=0.20, has_temporal_drift=False)
        self.assertEqual(r_iid.status, EnvelopeStatus.USE_STATELESS_SELECTIVE_PREDICTION)
        self.assertFalse(r_iid.temporal_memory_useful)

        r_ok = screen_operating_envelope(auroc_prim=0.82, error_corr=0.18, has_temporal_drift=True)
        self.assertEqual(r_ok.status, EnvelopeStatus.THREE_INVARIANTS_VALID)
        self.assertTrue(r_ok.lazy_gating_allowed)

    def test_synthetic_benchmark_determinism_and_invariants(self) -> None:
        run1 = run_synthetic_suite(cal_n=4, test_n=5, verbose=False)
        run2 = run_synthetic_suite(cal_n=4, test_n=5, verbose=False)
        self.assertEqual(run1["params"], run2["params"])
        self.assertEqual(run1["stats"], run2["stats"])
        self.assertGreaterEqual(run1["min_budget"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
