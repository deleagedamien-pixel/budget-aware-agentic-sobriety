defmodule SobrietyController do
  @moduledoc "Pure, immutable controller for budget-aware selective abstention (Python v3 parity)."

  alias SobrietyController.{Config, Decision, OperatingEnvelopeReport}

  @enforce_keys [:cfg]
  defstruct cfg: %Config{},
            budget: 95.0,
            cusum: 0.0,
            alert_active: false,
            calm_streak: 0,
            halted: false,
            crash_bankrupt: false,
            reserve_breached: false,
            step_count: 0,
            active_steps: 0,
            audit_steps: 0,
            ctrl_cost_total: 0.0,
            action_cost_total: 0.0

  def new(cfg_input \\ %Config{}) do
    cfg = Config.new(cfg_input)

    case Config.validate(cfg) do
      :ok -> {:ok, reset(%__MODULE__{cfg: cfg})}
      {:error, _} = err -> err
    end
  end

  def new!(cfg_input \\ %Config{}) do
    case new(cfg_input) do
      {:ok, ctrl} -> ctrl
      {:error, reason} -> raise ArgumentError, reason
    end
  end

  def reset(%__MODULE__{cfg: cfg}), do: %__MODULE__{cfg: cfg, budget: cfg.budget_cap}

  def should_audit(%__MODULE__{halted: true}, _sp), do: false
  def should_audit(%__MODULE__{cfg: %Config{use_orthogonal_verifier: false}}, _sp), do: false
  def should_audit(%__MODULE__{cfg: %Config{lazy_gating: false}}, _sp), do: true

  def should_audit(%__MODULE__{cfg: cfg} = ctrl, sp) do
    sp = sp * 1.0
    trig_sp = Config.effective_trigger_sp(cfg)
    hb = rem(ctrl.step_count, cfg.heartbeat) == 0

    if cfg.use_temporal_cusum and ctrl.alert_active do
      sp <= trig_sp or hb
    else
      cusum_trig = cfg.use_temporal_cusum and ctrl.cusum > cfg.trigger_cusum_ratio * cfg.cusum_hi
      sp > trig_sp or hb or cusum_trig
    end
  end

  def decide(%__MODULE__{cfg: cfg} = ctrl, sp, opts \\ []) do
    sp = sp * 1.0
    so = Keyword.get(opts, :so)
    act_cost = Keyword.get(opts, :act_cost)
    step_act_cost = if is_nil(act_cost), do: cfg.c_action, else: act_cost * 1.0
    use_res = Config.use_reserve?(cfg)
    floor = Config.reserve_floor(cfg)

    cond do
      ctrl.halted ->
        next = %{ctrl | step_count: ctrl.step_count + 1}
        {:ok, halt_decision(next, sp, "already_halted"), next}

      use_res and ctrl.budget <= floor + 1.0e-12 ->
        next = %{ctrl | halted: true, step_count: ctrl.step_count + 1}
        {:ok, halt_decision(next, sp, "reserve_floor_reached"), next}

      true ->
        did_audit = should_audit(ctrl, sp)

        if did_audit and is_nil(so) do
          {:error, :missing_orthogonal_signal}
        else
          do_decide(ctrl, sp, so, did_audit, step_act_cost, use_res, floor)
        end
    end
  end

  def decide!(%__MODULE__{} = ctrl, sp, opts \\ []) do
    case decide(ctrl, sp, opts) do
      {:ok, dec, next} ->
        {dec, next}

      {:error, :missing_orthogonal_signal} ->
        raise ArgumentError, "so is required when should_audit is true"
    end
  end

  def record_outcome(%__MODULE__{} = ctrl, is_crash, hit \\ 0.0) do
    hit = hit * 1.0

    if not is_crash or hit <= 0.0 do
      ctrl
    else
      {b, bk, h} =
        if ctrl.budget < hit,
          do: {0.0, true, true},
          else: {ctrl.budget - hit, ctrl.crash_bankrupt, ctrl.halted}

      {br, h} =
        if Config.use_reserve?(ctrl.cfg) and b < Config.reserve_floor(ctrl.cfg) - 1.0e-9,
          do: {true, true},
          else: {ctrl.reserve_breached, h}

      %{ctrl | budget: b, crash_bankrupt: bk, reserve_breached: br, halted: h}
    end
  end

  def status(%__MODULE__{cfg: cfg} = ctrl) do
    floor = Config.reserve_floor(cfg)

    %{
      step_count: ctrl.step_count,
      active_steps: ctrl.active_steps,
      audit_steps: ctrl.audit_steps,
      budget: ctrl.budget,
      reserve_floor: floor,
      reserve_intact: ctrl.budget >= floor - 1.0e-6,
      reserve_breached: ctrl.reserve_breached,
      cusum: ctrl.cusum,
      alert_active: ctrl.alert_active,
      halted: ctrl.halted,
      crash_bankrupt: ctrl.crash_bankrupt
    }
  end

  def llm_risk_signals(gen_conf, opts \\ []) do
    ga = Keyword.get(opts, :gen_answer)
    va = Keyword.get(opts, :ver_answer)
    vc = Keyword.get(opts, :ver_confidence)
    sc = Keyword.get(opts, :confidence_scale)

    with {:ok, p_gen} <- norm_conf(gen_conf, sc) do
      sp = clip(1.0 - p_gen, 0.0, 1.0)

      if is_nil(va) do
        {:ok, {sp, nil}}
      else
        res = if is_nil(vc), do: {:ok, 0.80}, else: norm_conf(vc, sc)

        with {:ok, p_ver} <- res do
          so =
            if ga != va,
              do: clip(0.50 + 0.50 * p_ver, 0.0, 1.0),
              else: clip(0.50 * (1.0 - p_ver), 0.0, 1.0)

          {:ok, {sp, so}}
        end
      end
    end
  end

  def llm_risk_signals!(gen_conf, opts \\ []) do
    case llm_risk_signals(gen_conf, opts) do
      {:ok, pair} -> pair
      {:error, reason} -> raise ArgumentError, reason
    end
  end

  defp norm_conf(conf, nil) do
    v = conf * 1.0
    if v > 1.0, do: {:ok, clip(v / 100.0, 0.0, 1.0)}, else: {:ok, clip(v, 0.0, 1.0)}
  end

  defp norm_conf(conf, scale) do
    s = scale * 1.0

    if s <= 0.0,
      do: {:error, "confidence_scale must be positive"},
      else: {:ok, clip(conf * 1.0 / s, 0.0, 1.0)}
  end

  defp clip(x, lo, _hi) when x < lo, do: lo
  defp clip(x, _lo, hi) when x > hi, do: hi
  defp clip(x, _lo, _hi), do: x

  defp fmt(val, dec), do: :erlang.float_to_binary(val * 1.0, decimals: dec)

  defp fmt_s(val, dec) do
    s = fmt(val, dec)
    if String.starts_with?(s, "-"), do: s, else: "+" <> s
  end

  def screen_operating_envelope(auroc_prim, error_corr, opts \\ []) do
    a = auroc_prim * 1.0
    c = error_corr * 1.0
    drift = Keyword.get(opts, :has_temporal_drift, true)
    min_a = Keyword.get(opts, :min_auroc_for_lazy, 0.70) * 1.0
    max_c = Keyword.get(opts, :max_error_corr, 0.50) * 1.0
    lazy_ok = a >= min_a
    orth_ok = c < max_c

    cond do
      not orth_ok ->
        ex =
          if not lazy_ok,
            do:
              " Primary probe is also weak (AUROC < threshold): use a deterministic non-LLM oracle.",
            else: " Use primary signal only or a deterministic non-LLM oracle."

        %OperatingEnvelopeReport{
          status: :verifier_correlated_use_primary_or_oracle,
          use_orthogonal_verifier: false,
          lazy_gating_allowed: false,
          use_temporal_cusum: drift,
          auroc_prim: a,
          error_corr: c,
          rationale:
            "Verifier error correlation too high (rho=#{fmt_s(c, 3)} >= #{fmt(max_c, 2)}); disabling external orthogonal audit.#{ex}"
        }

      not lazy_ok ->
        %OperatingEnvelopeReport{
          status: :use_full_orthogonal_audit,
          use_orthogonal_verifier: true,
          lazy_gating_allowed: false,
          use_temporal_cusum: drift,
          auroc_prim: a,
          error_corr: c,
          rationale:
            "Primary probe discrimination too weak (AUROC=#{fmt(a, 3)} < #{fmt(min_a, 2)}); orthogonal verifier is low-correlation (rho=#{fmt_s(c, 3)}). Disable lazy gating."
        }

      not drift ->
        %OperatingEnvelopeReport{
          status: :use_stateless_selective_prediction,
          use_orthogonal_verifier: true,
          lazy_gating_allowed: true,
          use_temporal_cusum: false,
          auroc_prim: a,
          error_corr: c,
          rationale:
            "Stream is stationary/i.i.d. without temporal drift; stateless selective prediction avoids unnecessary hysteresis drag."
        }

      true ->
        %OperatingEnvelopeReport{
          status: :three_invariants_valid,
          use_orthogonal_verifier: true,
          lazy_gating_allowed: true,
          use_temporal_cusum: true,
          auroc_prim: a,
          error_corr: c,
          rationale:
            "Operating envelope satisfied (AUROC=#{fmt(a, 3)} >= #{fmt(min_a, 2)}, rho=#{fmt_s(c, 3)} < #{fmt(max_c, 2)}, non-stationary regime)."
        }
    end
  end

  defp do_decide(%__MODULE__{cfg: cfg} = ctrl, sp, so, did_audit, act_cost, use_res, floor) do
    ctrl_cost = if did_audit, do: cfg.c_orth_audit, else: cfg.c_cheap_probe
    sig = if did_audit, do: (1.0 - cfg.orth_weight) * sp + cfg.orth_weight * (so * 1.0), else: sp
    sig_hi = cfg.mu_ref + cfg.sig_hi_delta

    {cusum, alert, streak, abstain} =
      if cfg.use_temporal_cusum do
        cusum_lo = cfg.cusum_lo_ratio * cfg.cusum_hi
        sig_lo = max(0.05, cfg.mu_ref - cfg.sig_lo_delta)
        c = min(Config.effective_cusum_max(cfg), max(0.0, ctrl.cusum + (sig - cfg.mu_ref)))
        entry = c >= cfg.cusum_hi or sig >= sig_hi
        calm = c <= cusum_lo and sig < sig_lo

        {na, ns} =
          cond do
            entry ->
              {true, 0}

            ctrl.alert_active and calm ->
              s = ctrl.calm_streak + 1
              if s >= cfg.hyst_steps, do: {false, 0}, else: {true, s}

            ctrl.alert_active ->
              {true, 0}

            true ->
              {false, ctrl.calm_streak}
          end

        {c, na, ns, na}
      else
        {0.0, false, 0, sig >= sig_hi}
      end

    base = %{
      ctrl
      | cusum: cusum,
        alert_active: alert,
        calm_streak: streak,
        step_count: ctrl.step_count + 1
    }

    if abstain do
      do_abstain(base, did_audit, ctrl_cost, sig, use_res, floor)
    else
      do_act(base, did_audit, ctrl_cost, act_cost, sig, use_res, floor)
    end
  end

  defp do_abstain(%__MODULE__{cfg: cfg} = ctrl, did_audit, ctrl_cost, sig, use_res, floor) do
    cond do
      ctrl.budget < ctrl_cost ->
        h = %{ctrl | halted: true}
        {:ok, halt_decision(h, sig, "budget_insufficient_for_ctrl"), h}

      use_res and ctrl.budget - ctrl_cost < floor - 1.0e-12 ->
        h = %{ctrl | halted: true}
        {:ok, halt_decision(h, sig, "reserve_floor_protected"), h}

      true ->
        nb = ctrl.budget - ctrl_cost

        nc =
          if cfg.use_temporal_cusum, do: max(0.0, ctrl.cusum - cfg.cusum_decay), else: ctrl.cusum

        aud = ctrl.audit_steps + if(did_audit, do: 1, else: 0)

        next = %{
          ctrl
          | budget: nb,
            ctrl_cost_total: ctrl.ctrl_cost_total + ctrl_cost,
            audit_steps: aud,
            cusum: nc
        }

        dec = %Decision{
          action: :abstain,
          reliable: false,
          did_audit: did_audit,
          ctrl_cost: ctrl_cost,
          signal: sig,
          cusum: nc,
          budget_remaining: nb,
          reason: "drift_or_anomaly_alert"
        }

        {:ok, dec, next}
    end
  end

  defp do_act(%__MODULE__{cfg: cfg} = ctrl, did_audit, ctrl_cost, act_cost, sig, use_res, floor) do
    needed = ctrl_cost + act_cost

    cond do
      ctrl.budget < needed ->
        h = %{ctrl | halted: true}
        {:ok, halt_decision(h, sig, "budget_exhausted"), h}

      use_res and ctrl.budget - needed - cfg.max_crash_budget_hit < floor - 1.0e-12 ->
        h = %{ctrl | halted: true}
        {:ok, halt_decision(h, sig, "reserve_floor_protected"), h}

      true ->
        nb = ctrl.budget - needed
        aud = ctrl.audit_steps + if(did_audit, do: 1, else: 0)

        next = %{
          ctrl
          | budget: nb,
            ctrl_cost_total: ctrl.ctrl_cost_total + ctrl_cost,
            action_cost_total: ctrl.action_cost_total + act_cost,
            active_steps: ctrl.active_steps + 1,
            audit_steps: aud
        }

        dec = %Decision{
          action: :act,
          reliable: true,
          did_audit: did_audit,
          ctrl_cost: ctrl_cost,
          signal: sig,
          cusum: ctrl.cusum,
          budget_remaining: nb,
          reason: "nominal"
        }

        {:ok, dec, next}
    end
  end

  defp halt_decision(%__MODULE__{} = ctrl, sig, reason) do
    %Decision{
      action: :halt,
      reliable: false,
      did_audit: false,
      ctrl_cost: 0.0,
      signal: sig,
      cusum: ctrl.cusum,
      budget_remaining: ctrl.budget,
      reason: reason
    }
  end
end
