#!/usr/bin/env python3
"""
sobriety_controller.py
Minimal, zero-dependency controller for budget-aware selective abstention
under finite resources and asymmetric failure costs.

Copyright 2026 Damien Deleage
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import statistics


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
    """Configuration for the three-invariant sobriety controller."""
    budget_cap: float = 95.0
    reserve_ratio: float = 0.20          # 0.20 => 80/20 active/reserve split; 0.0 => no reserve
    c_action: float = 1.0
    c_cheap_probe: float = 0.003
    c_orth_audit: float = 0.08
    orth_weight: float = 0.70

    # Fixed-anchor CUSUM + 2-step hysteresis parameters
    mu_ref: float = 0.36
    cusum_hi: float = 0.60
    cusum_lo_ratio: float = 0.45
    sig_hi_delta: float = 0.16
    sig_lo_delta: float = 0.02
    cusum_decay: float = 0.08
    hyst_steps: int = 2

    # Lazy reflexive gating parameters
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
    lazy_gating_allowed: bool
    orthogonal_verifier_useful: bool
    temporal_memory_useful: bool
    auroc_prim: float
    error_corr: float
    rationale: str


def screen_operating_envelope(
    auroc_prim: float,
    error_corr: float,
    has_temporal_drift: bool = True,
    min_auroc_for_lazy: float = 0.70,
    max_error_corr: float = 0.50,
) -> OperatingEnvelopeReport:
    """
    Empirical pre-screening of the three-invariant operating envelope.

    Boundaries established on real LLM traces and non-stationary time series:
      - If AUROC(s_prim) < 0.70: primary probe cannot safely gate audits;
        lazy gating misses confident hallucinations -> run full orthogonal audit.
      - If error_corr >= 0.50: secondary verifier shares blind spots with generator ->
        prefer primary calibration or a deterministic/non-LLM oracle.
      - If no temporal persistence/drift (pure i.i.d. stream): CUSUM hysteresis
        adds unnecessary coverage drag -> prefer stateless selective prediction.
    """
    lazy_ok = auroc_prim >= min_auroc_for_lazy
    orth_ok = error_corr < max_error_corr

    if not lazy_ok and orth_ok:
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.USE_FULL_ORTHOGONAL_AUDIT,
            lazy_gating_allowed=False,
            orthogonal_verifier_useful=True,
            temporal_memory_useful=has_temporal_drift,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                f"Primary probe discrimination too weak (AUROC={auroc_prim:.3f} < {min_auroc_for_lazy:.2f}); "
                f"orthogonal verifier is low-correlation (rho={error_corr:+.3f}). Disable lazy gating."
            ),
        )

    if not orth_ok:
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE,
            lazy_gating_allowed=lazy_ok,
            orthogonal_verifier_useful=False,
            temporal_memory_useful=has_temporal_drift,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                f"Verifier error correlation too high (rho={error_corr:+.3f} >= {max_error_corr:.2f}); "
                "external LLM audit loses leverage. Use primary threshold or deterministic non-LLM oracle."
            ),
        )

    if not has_temporal_drift:
        return OperatingEnvelopeReport(
            status=EnvelopeStatus.USE_STATELESS_SELECTIVE_PREDICTION,
            lazy_gating_allowed=lazy_ok,
            orthogonal_verifier_useful=True,
            temporal_memory_useful=False,
            auroc_prim=auroc_prim,
            error_corr=error_corr,
            rationale=(
                "Stream is stationary/i.i.d. without temporal drift; stateless selective "
                "prediction avoids unnecessary hysteresis drag."
            ),
        )

    return OperatingEnvelopeReport(
        status=EnvelopeStatus.THREE_INVARIANTS_VALID,
        lazy_gating_allowed=True,
        orthogonal_verifier_useful=True,
        temporal_memory_useful=True,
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
      1. Lazy reflexive gating (alert-aware parsimonious orthogonal auditing)
      2. Fixed-anchor CUSUM + 2-step hysteresis (drift-blindness immunity)
      3. Configurable reserve floor with clean terminal HALT (reliable=False)
    """

    def __init__(self, cfg: ControllerConfig) -> None:
        if cfg.budget_cap <= 0.0:
            raise ValueError("budget_cap must be positive")
        if not (0.0 <= cfg.reserve_ratio < 1.0):
            raise ValueError("reserve_ratio must be in [0.0, 1.0)")
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.budget: float = self.cfg.budget_cap
        self.cusum: float = 0.0
        self.alert_active: bool = False
        self.calm_streak: int = 0
        self.halted: bool = False
        self.crash_bankrupt: bool = False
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
        if not self.cfg.lazy_gating:
            return True
        trig_sp = self.cfg.effective_trigger_sp
        hb = (self.step_count % self.cfg.heartbeat == 0)
        if self.alert_active:
            # During active alert, only audit on heartbeat or if s_prim drops to confirm recovery.
            return (sp <= trig_sp) or hb
        trig_cusum = self.cfg.trigger_cusum_ratio * self.cfg.cusum_hi
        return (sp > trig_sp) or hb or (self.cusum > trig_cusum)

    def decide(
        self,
        sp: float,
        so: float | None = None,
        act_cost: float | None = None,
    ) -> Decision:
        """
        Compute the next decision for primary signal `sp` and optional orthogonal
        signal `so` (used only when `should_audit(sp)` is True).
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

        if self.use_reserve and self.budget <= cfg.reserve_floor:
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

        cusum_lo = cfg.cusum_lo_ratio * cfg.cusum_hi
        sig_hi = cfg.mu_ref + cfg.sig_hi_delta
        sig_lo = max(0.05, cfg.mu_ref - cfg.sig_lo_delta)

        self.cusum = max(0.0, self.cusum + (sig - cfg.mu_ref))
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

        self.step_count += 1

        if self.alert_active:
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
            self.budget -= ctrl_cost
            self.ctrl_cost_total += ctrl_cost
            if did_audit:
                self.audit_steps += 1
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

        if self.use_reserve and (self.budget - needed < cfg.reserve_floor):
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
        """Apply post-action remediation cost on critical failure, never allowing negative budget."""
        if not is_crash or crash_budget_hit <= 0.0:
            return
        if self.budget < crash_budget_hit:
            self.budget = 0.0
            self.crash_bankrupt = True
            self.halted = True
        else:
            self.budget -= crash_budget_hit

    def status(self) -> dict:
        return {
            "step_count": self.step_count,
            "active_steps": self.active_steps,
            "audit_steps": self.audit_steps,
            "budget": self.budget,
            "reserve_floor": self.cfg.reserve_floor,
            "reserve_intact": self.budget >= self.cfg.reserve_floor - 1e-6,
            "cusum": self.cusum,
            "alert_active": self.alert_active,
            "halted": self.halted,
            "crash_bankrupt": self.crash_bankrupt,
        }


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

def compute_auroc(labels_correct: list[bool], scores_conf: list[float]) -> float:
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
    gen_correct: list[bool],
    ver_correct: list[bool],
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
