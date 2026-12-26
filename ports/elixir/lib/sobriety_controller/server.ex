defmodule SobrietyController.Server do
  @moduledoc """
  Optional OTP `GenServer` wrapper around the pure `SobrietyController` core.
  All state updates use synchronous `GenServer.call/2` to serialize budget accounting.
  """

  use GenServer

  alias SobrietyController.{Config, Decision}

  @gs_opts [:name, :timeout, :debug, :spawn_opt, :hibernate_after]

  @spec start_link(Config.t() | keyword()) :: GenServer.on_start()
  def start_link(opts \\ [])
  def start_link(%Config{} = cfg), do: start_with_config(cfg, [])

  def start_link(opts) when is_list(opts) do
    gs = Keyword.take(opts, @gs_opts)

    cfg =
      if Keyword.has_key?(opts, :config),
        do: Keyword.fetch!(opts, :config),
        else: Keyword.drop(opts, @gs_opts)

    start_with_config(cfg, gs)
  end

  defp start_with_config(cfg_input, gs_opts) do
    case SobrietyController.new(cfg_input) do
      {:ok, ctrl} -> GenServer.start_link(__MODULE__, ctrl, gs_opts)
      {:error, reason} -> {:error, {:invalid_config, reason}}
    end
  end

  @spec should_audit(GenServer.server(), number()) :: boolean()
  def should_audit(server, sp), do: GenServer.call(server, {:should_audit, sp})

  @spec decide(GenServer.server(), number(), keyword()) ::
          {:ok, Decision.t()} | {:error, :missing_orthogonal_signal}
  def decide(server, sp, opts \\ []), do: GenServer.call(server, {:decide, sp, opts})

  @spec record_outcome(GenServer.server(), boolean(), number()) :: :ok
  def record_outcome(server, is_crash, hit \\ 0.0),
    do: GenServer.call(server, {:record_outcome, is_crash, hit})

  @spec status(GenServer.server()) :: map()
  def status(server), do: GenServer.call(server, :status)

  @spec reset(GenServer.server()) :: :ok
  def reset(server), do: GenServer.call(server, :reset)

  @impl true
  def init(%SobrietyController{} = ctrl), do: {:ok, ctrl}

  def init(cfg_input) do
    case SobrietyController.new(cfg_input) do
      {:ok, ctrl} -> {:ok, ctrl}
      {:error, reason} -> {:stop, {:invalid_config, reason}}
    end
  end

  @impl true
  def handle_call({:should_audit, sp}, _from, ctrl),
    do: {:reply, SobrietyController.should_audit(ctrl, sp), ctrl}

  def handle_call({:decide, sp, opts}, _from, ctrl) do
    case SobrietyController.decide(ctrl, sp, opts) do
      {:ok, dec, next} -> {:reply, {:ok, dec}, next}
      {:error, _} = err -> {:reply, err, ctrl}
    end
  end

  def handle_call({:record_outcome, is_crash, hit}, _from, ctrl),
    do: {:reply, :ok, SobrietyController.record_outcome(ctrl, is_crash, hit)}

  def handle_call(:status, _from, ctrl), do: {:reply, SobrietyController.status(ctrl), ctrl}
  def handle_call(:reset, _from, ctrl), do: {:reply, :ok, SobrietyController.reset(ctrl)}
end
