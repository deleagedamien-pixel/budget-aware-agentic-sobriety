defmodule SobrietyController.Decision do
  @moduledoc "Immutable decision returned by `SobrietyController.decide/3`."

  @type action :: :act | :abstain | :halt

  @type t :: %__MODULE__{
          action: action(),
          reliable: boolean(),
          did_audit: boolean(),
          ctrl_cost: float(),
          signal: float(),
          cusum: float(),
          budget_remaining: float(),
          reason: String.t()
        }

  @enforce_keys [
    :action,
    :reliable,
    :did_audit,
    :ctrl_cost,
    :signal,
    :cusum,
    :budget_remaining,
    :reason
  ]
  defstruct [
    :action,
    :reliable,
    :did_audit,
    :ctrl_cost,
    :signal,
    :cusum,
    :budget_remaining,
    :reason
  ]
end
