defmodule SobrietyController.Config do
  @moduledoc """
  Immutable configuration struct for `SobrietyController`.
  """

  @type t :: %__MODULE__{
          budget_cap: float(),
          reserve_ratio: float(),
          c_action: float(),
          c_cheap_probe: float(),
          c_orth_audit: float(),
          orth_weight: float(),
          max_crash_budget_hit: float(),
          use_temporal_cusum: boolean(),
          mu_ref: float(),
          cusum_hi: float(),
          cusum_max: float() | nil,
          cusum_lo_ratio: float(),
          sig_hi_delta: float(),
          sig_lo_delta: float(),
          cusum_decay: float(),
          hyst_steps: pos_integer(),
          use_orthogonal_verifier: boolean(),
          lazy_gating: boolean(),
          trigger_sp: float() | nil,
          trigger_cusum_ratio: float(),
          heartbeat: pos_integer()
        }

  defstruct budget_cap: 95.0,
            reserve_ratio: 0.20,
            c_action: 1.0,
            c_cheap_probe: 0.003,
            c_orth_audit: 0.08,
            orth_weight: 0.70,
            max_crash_budget_hit: 0.0,
            use_temporal_cusum: true,
            mu_ref: 0.36,
            cusum_hi: 0.60,
            cusum_max: nil,
            cusum_lo_ratio: 0.45,
            sig_hi_delta: 0.16,
            sig_lo_delta: 0.02,
            cusum_decay: 0.08,
            hyst_steps: 2,
            use_orthogonal_verifier: true,
            lazy_gating: true,
            trigger_sp: nil,
            trigger_cusum_ratio: 0.65,
            heartbeat: 6

  @float_fields [
    :budget_cap,
    :reserve_ratio,
    :c_action,
    :c_cheap_probe,
    :c_orth_audit,
    :orth_weight,
    :max_crash_budget_hit,
    :mu_ref,
    :cusum_hi,
    :cusum_lo_ratio,
    :sig_hi_delta,
    :sig_lo_delta,
    :cusum_decay,
    :trigger_cusum_ratio
  ]

  @nullable_float_fields [:cusum_max, :trigger_sp]

  @spec new(t() | keyword() | map()) :: t()
  def new(%__MODULE__{} = cfg), do: normalize_floats(cfg)

  def new(attrs) when is_list(attrs) or is_map(attrs),
    do: __MODULE__ |> struct!(attrs) |> normalize_floats()

  @spec validate(t()) :: :ok | {:error, String.t()}
  def validate(%__MODULE__{} = cfg) do
    cond do
      cfg.budget_cap <= 0.0 ->
        {:error, "budget_cap must be positive"}

      cfg.reserve_ratio < 0.0 or cfg.reserve_ratio >= 1.0 ->
        {:error, "reserve_ratio must be in [0.0, 1.0)"}

      cfg.max_crash_budget_hit < 0.0 ->
        {:error, "max_crash_budget_hit must be non-negative"}

      cfg.cusum_hi <= 0.0 ->
        {:error, "cusum_hi must be positive"}

      not is_nil(cfg.cusum_max) and cfg.cusum_max < cfg.cusum_hi ->
        {:error, "cusum_max must be >= cusum_hi"}

      not is_integer(cfg.heartbeat) or cfg.heartbeat <= 0 ->
        {:error, "heartbeat must be positive"}

      not is_integer(cfg.hyst_steps) or cfg.hyst_steps <= 0 ->
        {:error, "hyst_steps must be positive"}

      true ->
        :ok
    end
  end

  @spec use_reserve?(t()) :: boolean()
  def use_reserve?(%__MODULE__{reserve_ratio: r}), do: r > 0.0

  @spec reserve_floor(t()) :: float()
  def reserve_floor(%__MODULE__{reserve_ratio: r, budget_cap: cap}), do: r * cap

  @spec effective_trigger_sp(t()) :: float()
  def effective_trigger_sp(%__MODULE__{trigger_sp: nil, mu_ref: mu}), do: mu + 0.06
  def effective_trigger_sp(%__MODULE__{trigger_sp: trig}), do: trig * 1.0

  @spec effective_cusum_max(t()) :: float()
  def effective_cusum_max(%__MODULE__{cusum_max: nil, cusum_hi: hi}), do: hi * 1.0
  def effective_cusum_max(%__MODULE__{cusum_max: cap}), do: cap * 1.0

  defp normalize_floats(%__MODULE__{} = cfg) do
    cfg = Enum.reduce(@float_fields, cfg, fn f, acc -> Map.update!(acc, f, &(&1 * 1.0)) end)

    Enum.reduce(@nullable_float_fields, cfg, fn f, acc ->
      Map.update!(acc, f, fn
        nil -> nil
        v -> v * 1.0
      end)
    end)
  end
end
