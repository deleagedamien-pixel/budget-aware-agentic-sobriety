#!/usr/bin/env python3
"""
sobriety_controller.py
Minimal, zero-dependency controller for budget-aware selective abstention
under finite resources and asymmetric failure costs.

Copyright 2026 Damien Deleage
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
import statistics
from typing import Sequence


class Action(str, Enum):
    ACT = "ACT"
    ABSTAIN = "ABSTAIN"
    HALT = "HALT"


class EnvelopeStatus(str, Enum):
    THREE_INVARIANTS_VALID = "THREE_INVARIANTS_VALID"
    USE_FULL_ORTHOGONAL_AUDIT = "USE_FULL_ORTHOGONAL_AUDIT"
    VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE = "VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE"
    USE_STATELESS_SELECTIVE_PREDICTION = "USE_STATELESS_SELECTIVE_PREDICTION"


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration for the budget-aware sobriety controller."""
    budget_cap: float = 95.0
    reserve_ratio: float = 0.20          # 0.20 => 80/20 split; 0.0 => no protected reserve
    c_action: float = 1.0
    c_cheap_probe: float = 0.003
    c_orth_audit: float = 0.08
    orth_weight: float = 0.70
    max_crash_budget_hit: float = 0.0    # Reserved before ACT so bounded crashes never breach reserve_floor

    # Fixed-anchor bounded CUSUM + hysteresis parameters
    use_temporal_cusum: bool = True
    mu_ref: float = 0.36
    cusum_hi: float = 0.60
    cusum_max: float | None = None       # Anti-windup cap; defaults to cusum_hi if None
    cusum_lo_ratio: float = 0.45
    sig_hi_delta: float = 0.16
    sig_lo_delta: float = 0.02
    cusum_decay: float = 0.08
    hyst_steps: int = 2

    # Orthogonal verification & lazy reflexive gating
    use_orthogonal_verifier: bool = True
    lazy_gating: bool = True
    trigger_sp: float | None = None      # Defaults to mu_ref + 0.06 if None
    trigger_cusum_ratio: float = 0.65
    heartbeat: int = 6

    @property
    def reserve_floor(self) -> float:
        return self.reserve_ratio * self.budget_cap

    @property
    def effective_trigger_sp(self) -> float:
        return (self.mu_ref + 0.06) if self.trigger_sp is None else self.trigger_sp

    @property
    def effective_cusum_max(self) -> float:
        return self.cusum_hi if self.cusum_max is None else self.cusum_max


@dataclass(frozen=True)
class Decision:
    action: Action
    reliable: bool
    did_audit: bool
    ctrl_cost: float
    signal: float
    cusum: float
    budget_remaining: float
    reason: str


@dataclass(frozen=True)
class OperatingEnvelopeReport:
    status: EnvelopeStatus
    use_orthogonal_verifier: bool
    lazy_gating_allowed: bool
    use_temporal_cusum: bool
    auroc_prim: float
    error_corr: float
    rationale: str

    @property
    def orthogonal_verifier_useful(self) -> bool:
        return self.use_orthogonal_verifier

    @property
    def temporal_memory_useful(self) -> bool:
        return self.use_temporal_cusum

    def controller_flags(self) -> dict[str, bool]:
        """Return safe keyword flags ready to unpack into ControllerConfig(**report.controller_flags())."""
        return {
            "use_orthogonal_verifier": self.use_orthogonal_verifier,
            "lazy_gating": self.lazy_gating_allowed,
            "use_temporal_cusum": self.use_temporal_cusum,
        }


@dataclass(frozen=True)
class CalibrationResult:
    """Output of calibrate_controller(): ready-to-use config plus calibration diagnostics."""
    config: ControllerConfig
    envelope: OperatingEnvelopeReport | None
    calibration_utility: float
    calibration_error_rate: float
    calibration_coverage: float
    mu_ref: float
    cusum_hi: float
    trigger_sp: float


def screen_operating_envelope(
    auroc_prim: float,
    error_corr: float,
    has_temporal_drift: bool = True,
    min_auroc_for_lazy: float = 0.70,
    max_error_corr: float = 0.50,
) -> OperatingEnvelopeReport:
    """
    Empirical pre-screening of the controller operating envelope.

    Rules:
      - If error_corr >= max_error_corr: verifier shares blind spots with generator ->
        disable orthogonal verification (use_orthogonal_verifier=False, lazy_gating_allowed=False).
      - Else if auroc_prim < min_auroc_for_lazy: primary probe cannot safely gate audits ->
        keep orthogonal verifier enabled and disable lazy gating (lazy_gating_allowed=False).
      - Else if not has_temporal_drift: pure i.i.d. stream ->
        disable CUSUM/hysteresis memory (use_temporal_cusum=False).
      - Else: all three invariants are valid.
    """
    lazy_ok = auroc_prim >= min_auroc_for_lazy
    orth_ok = error_corr < max_error_corr

    if not orth_ok:
        extra = (
            " Primary probe is also weak (AUROC < threshold): use a deterministic non-LLM oracle."
            if not lazy_ok
            else " Use primary signal only or a deterministic non-LLM oracle."
        )
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE,
            use_orthogonal_verifier=False,
            lazy_gating_allowed=False,
            use_temporal_cusum=has_temporal_drift,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                f"Verifier error correlation too high (rho={error_corr:+.3f} >= {max_error_corr:.2f}); "
                f"disabling external orthogonal audit.{extra}"
            ),
        )

    if not lazy_ok:
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.USE_FULL_ORTHOGONAL_AUDIT,
            use_orthogonal_verifier=True,
            lazy_gating_allowed=False,
            use_temporal_cusum=has_temporal_drift,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                f"Primary probe discrimination too weak (AUROC={auroc_prim:.3f} < {min_auroc_for_lazy:.2f}); "
                f"orthogonal verifier is low-correlation (rho={error_corr:+.3f}). Disable lazy gating."
            ),
        )

    if not has_temporal_drift:
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.USE_STATELESS_SELECTIVE_PREDICTION,
            use_orthogonal_verifier=True,
            lazy_gating_allowed=True,
            use_temporal_cusum=False,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                "Stream is stationary/i.i.d. without temporal drift; stateless selective "
                "prediction avoids unnecessary hysteresis drag."
            ),
        )

    return OperatingEnvelopeReport(
        status=EnvelopeStatus.THREE_INVARIANTS_VALID,
        use_orthogonal_verifier=True,
        lazy_gating_allowed=True,
        use_temporal_cusum=True,
        auroc_prim=auroc_prim,
        error_corr=error_corr,
        rationale=(
            f"Operating envelope satisfied (AUROC={auroc_prim:.3f} >= {min_auroc_for_lazy:.2f}, "
            f"rho={error_corr:+.3f} < {max_error_corr:.2f}, non-stationary regime)."
        ),
    )


class SobrietyController:
    """
    Unified three-invariant controller:
      1. Alert-aware lazy reflexive gating (or disabled/full audit per operating envelope)
      2. Bounded fixed-anchor CUSUM (anti-windup) + hysteresis (or stateless mode on i.i.d. streams)
      3. Configurable reserve floor with crash-buffer provisioning and clean terminal HALT
    """

    def __init__(self, cfg: ControllerConfig) -> None:
        if cfg.budget_cap <= 0.0:
            raise ValueError("budget_cap must be positive")
        if not (0.0 <= cfg.reserve_ratio < 1.0):
            raise ValueError("reserve_ratio must be in [0.0, 1.0)")
        if cfg.max_crash_budget_hit < 0.0:
            raise ValueError("max_crash_budget_hit must be non-negative")
        if cfg.cusum_hi <= 0.0:
            raise ValueError("cusum_hi must be positive")
        if cfg.cusum_max is not None and cfg.cusum_max < cfg.cusum_hi:
            raise ValueError("cusum_max must be >= cusum_hi")
        if cfg.heartbeat <= 0:
            raise ValueError("heartbeat must be positive")
        if cfg.hyst_steps <= 0:
            raise ValueError("hyst_steps must be positive")
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.budget: float = self.cfg.budget_cap
        self.cusum: float = 0.0
        self.alert_active: bool = False
        self.calm_streak: int = 0
        self.halted: bool = False
        self.crash_bankrupt: bool = False
        self.reserve_breached: bool = False
        self.step_count: int = 0
        self.active_steps: int = 0
        self.audit_steps: int = 0
        self.ctrl_cost_total: float = 0.0
        self.action_cost_total: float = 0.0

    @property
    def use_reserve(self) -> bool:
        return self.cfg.reserve_ratio > 0.0

    def should_audit(self, sp: float) -> bool:
        """Determine whether to invoke the expensive orthogonal verifier on this step."""
        if self.halted or not self.cfg.use_orthogonal_verifier:
            return False
        if not self.cfg.lazy_gating:
            return True
        trig_sp = self.cfg.effective_trigger_sp
        hb = (self.step_count % self.cfg.heartbeat == 0)
        if self.cfg.use_temporal_cusum and self.alert_active:
            # During active alert, only audit on heartbeat or if s_prim drops to confirm recovery.
            return (sp <= trig_sp) or hb
        trig_cusum = self.cfg.trigger_cusum_ratio * self.cfg.cusum_hi
        cusum_trig = self.cfg.use_temporal_cusum and (self.cusum > trig_cusum)
        return (sp > trig_sp) or hb or cusum_trig

    def decide(
        self,
        sp: float,
        so: float | None = None,
        act_cost: float | None = None,
    ) -> Decision:
        """
        Compute the next decision for primary signal `sp` and optional orthogonal
        signal `so` (used only when `should_audit(sp)` is True).
        HALT is terminal until `reset()` is called.
        """
        cfg = self.cfg
        step_act_cost = cfg.c_action if act_cost is None else act_cost

        if self.halted:
            self.step_count += 1
            return Decision(
                action=Action.HALT,
                reliable=False,
                did_audit=False,
                ctrl_cost=0.0,
                signal=sp,
                cusum=self.cusum,
                budget_remaining=self.budget,
                reason="already_halted",
            )

        if self.use_reserve and self.budget <= cfg.reserve_floor + 1e-12:
            self.halted = True
            self.step_count += 1
            return Decision(
                action=Action.HALT,
                reliable=False,
                did_audit=False,
                ctrl_cost=0.0,
                signal=sp,
                cusum=self.cusum,
                budget_remaining=self.budget,
                reason="reserve_floor_reached",
            )

        did_audit = self.should_audit(sp)
        if did_audit and so is None:
            raise ValueError("Orthogonal signal `so` is required when should_audit(sp) is True.")

        ctrl_cost = cfg.c_orth_audit if did_audit else cfg.c_cheap_probe
        sig = ((1.0 - cfg.orth_weight) * sp + cfg.orth_weight * float(so)) if did_audit else sp
        sig_hi = cfg.mu_ref + cfg.sig_hi_delta

        if cfg.use_temporal_cusum:
            cusum_lo = cfg.cusum_lo_ratio * cfg.cusum_hi
            sig_lo = max(0.05, cfg.mu_ref - cfg.sig_lo_delta)

            # Bounded CUSUM prevents integrator windup during prolonged crises.
            self.cusum = min(
                cfg.effective_cusum_max,
                max(0.0, self.cusum + (sig - cfg.mu_ref)),
            )
            entry = (self.cusum >= cfg.cusum_hi) or (sig >= sig_hi)
            calm_cond = (self.cusum <= cusum_lo) and (sig < sig_lo)

            if entry:
                self.alert_active = True
                self.calm_streak = 0
            elif self.alert_active:
                if calm_cond:
                    self.calm_streak += 1
                    if self.calm_streak >= cfg.hyst_steps:
                        self.alert_active = False
                        self.calm_streak = 0
                else:
                    self.calm_streak = 0
            should_abstain = self.alert_active
        else:
            self.cusum = 0.0
            self.alert_active = False
            self.calm_streak = 0
            should_abstain = sig >= sig_hi

        self.step_count += 1

        if should_abstain:
            if self.budget < ctrl_cost:
                self.halted = True
                return Decision(
                    action=Action.HALT,
                    reliable=False,
                    did_audit=False,
                    ctrl_cost=0.0,
                    signal=sig,
                    cusum=self.cusum,
                    budget_remaining=self.budget,
                    reason="budget_insufficient_for_ctrl",
                )
            if self.use_reserve and (self.budget - ctrl_cost < cfg.reserve_floor - 1e-12):
                self.halted = True
                return Decision(
                    action=Action.HALT,
                    reliable=False,
                    did_audit=False,
                    ctrl_cost=0.0,
                    signal=sig,
                    cusum=self.cusum,
                    budget_remaining=self.budget,
                    reason="reserve_floor_protected",
                )
            self.budget -= ctrl_cost
            self.ctrl_cost_total += ctrl_cost
            if did_audit:
                self.audit_steps += 1
            if cfg.use_temporal_cusum:
                self.cusum = max(0.0, self.cusum - cfg.cusum_decay)
            return Decision(
                action=Action.ABSTAIN,
                reliable=False,
                did_audit=did_audit,
                ctrl_cost=ctrl_cost,
                signal=sig,
                cusum=self.cusum,
                budget_remaining=self.budget,
                reason="drift_or_anomaly_alert",
            )

        needed = ctrl_cost + step_act_cost
        if self.budget < needed:
            self.halted = True
            return Decision(
                action=Action.HALT,
                reliable=False,
                did_audit=False,
                ctrl_cost=0.0,
                signal=sig,
                cusum=self.cusum,
                budget_remaining=self.budget,
                reason="budget_exhausted",
            )

        # Provision max_crash_budget_hit before acting so bounded crashes cannot breach reserve_floor.
        if self.use_reserve and (
            self.budget - needed - cfg.max_crash_budget_hit < cfg.reserve_floor - 1e-12
        ):
            self.halted = True
            return Decision(
                action=Action.HALT,
                reliable=False,
                did_audit=False,
                ctrl_cost=0.0,
                signal=sig,
                cusum=self.cusum,
                budget_remaining=self.budget,
                reason="reserve_floor_protected",
            )

        self.budget -= needed
        self.ctrl_cost_total += ctrl_cost
        self.action_cost_total += step_act_cost
        self.active_steps += 1
        if did_audit:
            self.audit_steps += 1
        return Decision(
            action=Action.ACT,
            reliable=True,
            did_audit=did_audit,
            ctrl_cost=ctrl_cost,
            signal=sig,
            cusum=self.cusum,
            budget_remaining=self.budget,
            reason="nominal",
        )

    def record_outcome(self, is_crash: bool, crash_budget_hit: float = 0.0) -> None:
        """
        Apply post-action remediation cost on critical failure, never allowing negative budget.
        If `crash_budget_hit <= cfg.max_crash_budget_hit`, reserve_floor is mathematically preserved.
        If an unmodeled crash exceeds `max_crash_budget_hit` and breaches reserve_floor, the real
        loss is still recorded honestly, `reserve_breached` is flagged, and the controller halts.
        """
        if not is_crash or crash_budget_hit <= 0.0:
            return
        if self.budget < crash_budget_hit:
            self.budget = 0.0
            self.crash_bankrupt = True
            self.halted = True
        else:
            self.budget -= crash_budget_hit
        if self.use_reserve and self.budget < self.cfg.reserve_floor - 1e-9:
            self.reserve_breached = True
            self.halted = True

    def status(self) -> dict:
        return {
            "step_count": self.step_count,
            "active_steps": self.active_steps,
            "audit_steps": self.audit_steps,
            "budget": self.budget,
            "reserve_floor": self.cfg.reserve_floor,
            "reserve_intact": self.budget >= self.cfg.reserve_floor - 1e-6,
            "reserve_breached": self.reserve_breached,
            "cusum": self.cusum,
            "alert_active": self.alert_active,
            "halted": self.halted,
            "crash_bankrupt": self.crash_bankrupt,
        }


# --- Developer helpers: signal extraction & calibration ---

def _norm_conf(conf: float, confidence_scale: float | None = None) -> float:
    if confidence_scale is not None:
        if confidence_scale <= 0.0:
            raise ValueError("confidence_scale must be positive")
        return clip(float(conf) / float(confidence_scale), 0.0, 1.0)
    val = float(conf)
    if val > 1.0:
        return clip(val / 100.0, 0.0, 1.0)
    return clip(val, 0.0, 1.0)


def llm_risk_signals(
    gen_confidence: float,
    gen_answer: object | None = None,
    ver_answer: object | None = None,
    ver_confidence: float | None = None,
    confidence_scale: float | None = None,
) -> tuple[float, float | None]:
    """
    Convert black-box LLM generator/verifier outputs into risk signals (sp, so) in [0, 1].

    Parameters:
      gen_confidence: generator confidence in [0, 1] (probability) or [0, 100] (percentage).
      gen_answer:     generator's proposed answer (needed only when ver_answer is provided).
      ver_answer:     orthogonal verifier's answer (pass None on steps without audit).
      ver_confidence: verifier confidence in [0, 1] or [0, 100] (defaults to 0.80 if omitted).
      confidence_scale: optional explicit scale (e.g., 1.0 or 100.0).

    Returns:
      (sp, so): `sp = 1 - p_gen` in [0, 1]; `so` is None if `ver_answer` is None, else:
        - disagreement (`gen_answer != ver_answer`): `0.50 + 0.50 * p_ver` in [0.5, 1.0]
        - agreement    (`gen_answer == ver_answer`): `0.50 * (1.0 - p_ver)` in [0.0, 0.5]
    """
    p_gen = _norm_conf(gen_confidence, confidence_scale)
    sp = clip(1.0 - p_gen, 0.0, 1.0)
    if ver_answer is None:
        return sp, None
    p_ver = 0.80 if ver_confidence is None else _norm_conf(ver_confidence, confidence_scale)
    if gen_answer != ver_answer:
        so = clip(0.50 + 0.50 * p_ver, 0.0, 1.0)
    else:
        so = clip(0.50 * (1.0 - p_ver), 0.0, 1.0)
    return sp, so


def calibrate_controller(
    s_prim: Sequence[float],
    is_crash: Sequence[bool],
    s_orth: Sequence[float] | None = None,
    gain: Sequence[float] | float = 1.5,
    base_config: ControllerConfig | None = None,
    ver_correct: Sequence[bool] | None = None,
    has_temporal_drift: bool = True,
    c_type1_abstain: float = 0.25,
    c_type2_crash: float = 18.0,
    crash_budget_hit: float | None = None,
    mu_grid: Sequence[float] = (0.16, 0.22, 0.28, 0.34, 0.42, 0.50),
    h_grid: Sequence[float] = (0.25, 0.40, 0.60, 0.80),
) -> CalibrationResult:
    """
    Calibrate `(mu_ref, cusum_hi, trigger_sp)` strictly on a labeled calibration split
    and automatically apply operating-envelope screening when `ver_correct` is provided.
    """
    n = len(s_prim)
    if n == 0 or len(is_crash) != n:
        raise ValueError("s_prim and is_crash must be non-empty sequences of equal length.")
    if s_orth is not None and len(s_orth) != n:
        raise ValueError("s_orth must have the same length as s_prim.")
    if ver_correct is not None and len(ver_correct) != n:
        raise ValueError("ver_correct must have the same length as s_prim.")
    if isinstance(gain, (int, float)):
        gains = [float(gain)] * n
    else:
        if len(gain) != n:
            raise ValueError("gain sequence must have the same length as s_prim.")
        gains = [float(g) for g in gain]

    base = base_config if base_config is not None else ControllerConfig(budget_cap=max(20.0, 0.80 * n))
    hit = base.max_crash_budget_hit if crash_budget_hit is None else float(crash_budget_hit)

    envelope: OperatingEnvelopeReport | None = None
    if s_orth is None:
        use_orth = False
        lazy_gating = False
        use_cusum = has_temporal_drift
    elif ver_correct is not None:
        gen_ok = [not bool(c) for c in is_crash]
        auroc = compute_auroc(gen_ok, [1.0 - float(sp) for sp in s_prim])
        rho = compute_error_correlation(gen_ok, [bool(v) for v in ver_correct])
        envelope = screen_operating_envelope(auroc, rho, has_temporal_drift=has_temporal_drift)
        flags = envelope.controller_flags()
        use_orth = flags["use_orthogonal_verifier"]
        lazy_gating = flags["lazy_gating"]
        use_cusum = flags["use_temporal_cusum"]
    else:
        use_orth = base.use_orthogonal_verifier
        lazy_gating = base.lazy_gating
        use_cusum = base.use_temporal_cusum if has_temporal_drift else False

    sp_med = sorted(float(x) for x in s_prim)[n // 2]
    h_candidates = tuple(h_grid) if use_cusum else (base.cusum_hi,)

    best_score: tuple[float, int] | None = None
    best_result: CalibrationResult | None = None

    for mu in mu_grid:
        mu_f = float(mu)
        trig_sp = (
            base.trigger_sp
            if base.trigger_sp is not None
            else clip(max(sp_med, mu_f + 0.04), 0.08, 0.75)
        )
        for h in h_candidates:
            h_f = float(h)
            cand_cfg = replace(
                base,
                mu_ref=mu_f,
                cusum_hi=h_f,
                trigger_sp=trig_sp,
                use_orthogonal_verifier=use_orth,
                lazy_gating=lazy_gating,
                use_temporal_cusum=use_cusum,
                max_crash_budget_hit=max(base.max_crash_budget_hit, hit) if base.reserve_ratio > 0.0 else base.max_crash_budget_hit,
            )
            ctrl = SobrietyController(cand_cfg)
            util = 0.0
            errors = 0
            for t in range(n):
                sp = float(s_prim[t])
                so = float(s_orth[t]) if (s_orth is not None and ctrl.should_audit(sp)) else None
                dec = ctrl.decide(sp=sp, so=so)
                if dec.action in (Action.HALT, Action.ABSTAIN):
                    util -= c_type1_abstain
                else:
                    if is_crash[t]:
                        errors += 1
                        util -= c_type2_crash
                        ctrl.record_outcome(True, hit)
                    else:
                        util += gains[t]

            score = (util, -errors)
            if best_score is None or score > best_score:
                best_score = score
                err_rate = 100.0 * errors / max(1, ctrl.active_steps)
                cov = 100.0 * ctrl.active_steps / n
                best_result = CalibrationResult(
                    config=cand_cfg,
                    envelope=envelope,
                    calibration_utility=util,
                    calibration_error_rate=err_rate,
                    calibration_coverage=cov,
                    mu_ref=mu_f,
                    cusum_hi=h_f,
                    trigger_sp=trig_sp,
                )

    assert best_result is not None
    return best_result


# --- Strictly causal scale normalizers (zero future leakage, zero bfill) ---

def causal_rolling_std(series: list[float], w: int, cal_end: int) -> list[float]:
    """Strictly causal rolling std using ONLY indices [i-w, ..., i-1]. Floor from cal split only."""
    n = len(series)
    raw_stds: list[float | None] = [None] * n
    cal_stds: list[float] = []
    for i in range(w, n):
        win = series[i - w : i]
        sd = statistics.stdev(win) if len(win) > 1 else 0.0
        raw_stds[i] = sd
        if i < cal_end and sd > 1e-9:
            cal_stds.append(sd)
    floor_sd = max(1e-6, sorted(cal_stds)[len(cal_stds) // 4] if cal_stds else 1e-3)
    return [floor_sd if (s is None or s < floor_sd) else s for s in raw_stds]


def causal_expanding_std(series: list[float], min_periods: int, cal_end: int) -> list[float]:
    """Strictly causal expanding std using ONLY indices [0, ..., i-1]. Floor from cal split only."""
    n = len(series)
    raw_stds: list[float | None] = [None] * n
    cal_stds: list[float] = []
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        if i >= min_periods:
            sd = math.sqrt(m2 / max(1, i - 1))
            raw_stds[i] = sd
            if i < cal_end and sd > 1e-9:
                cal_stds.append(sd)
        x = series[i]
        delta = x - mean
        mean += delta / (i + 1)
        m2 += delta * (x - mean)
    floor_sd = max(1e-6, sorted(cal_stds)[len(cal_stds) // 4] if cal_stds else 1e-3)
    return [floor_sd if (s is None or s < floor_sd) else s for s in raw_stds]


# --- Statistical pre-screening utilities ---

def compute_auroc(labels_correct: Sequence[bool], scores_conf: Sequence[float]) -> float:
    """Exact Type-2 AUROC (Mann-Whitney U) with tie handling."""
    pairs = sorted(zip(scores_conf, labels_correct), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            if pairs[k][1]:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def compute_error_correlation(
    gen_correct: Sequence[bool],
    ver_correct: Sequence[bool],
) -> float:
    """Empirical phi correlation rho_hat between generator errors and verifier errors."""
    n11 = n10 = n01 = n00 = 0
    for gc, vc in zip(gen_correct, ver_correct):
        eg = 0 if gc else 1
        ev = 0 if vc else 1
        if eg == 1 and ev == 1:
            n11 += 1
        elif eg == 1 and ev == 0:
            n10 += 1
        elif eg == 0 and ev == 1:
            n01 += 1
        else:
            n00 += 1
    denom = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    return (n11 * n00 - n10 * n01) / denom if denom > 0 else 0.0
