defmodule SobrietyController.OperatingEnvelopeReport do
  @moduledoc "Result of `SobrietyController.screen_operating_envelope/3`."

  @type status ::
          :three_invariants_valid
          | :use_full_orthogonal_audit
          | :verifier_correlated_use_primary_or_oracle
          | :use_stateless_selective_prediction

  @type t :: %__MODULE__{
          status: status(),
          use_orthogonal_verifier: boolean(),
          lazy_gating_allowed: boolean(),
          use_temporal_cusum: boolean(),
          auroc_prim: float(),
          error_corr: float(),
          rationale: String.t()
        }

  @enforce_keys [
    :status,
    :use_orthogonal_verifier,
    :lazy_gating_allowed,
    :use_temporal_cusum,
    :auroc_prim,
    :error_corr,
    :rationale
  ]

  defstruct @enforce_keys

  @spec controller_flags(t()) :: %{
          use_orthogonal_verifier: boolean(),
          lazy_gating: boolean(),
          use_temporal_cusum: boolean()
        }
  def controller_flags(%__MODULE__{} = r) do
    %{
      use_orthogonal_verifier: r.use_orthogonal_verifier,
      lazy_gating: r.lazy_gating_allowed,
      use_temporal_cusum: r.use_temporal_cusum
    }
  end
end
