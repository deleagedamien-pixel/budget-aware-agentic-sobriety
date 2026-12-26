defmodule SobrietyController.ServerTest do
  use ExUnit.Case, async: true

  alias SobrietyController.{Config, Server}

  test "supervised GenServer enforces reserve, handles missing so safely, and resets" do
    cfg =
      Config.new(
        budget_cap: 20.0,
        reserve_ratio: 0.20,
        c_action: 1.0,
        max_crash_budget_hit: 4.0,
        lazy_gating: false
      )

    server = start_supervised!({Server, config: cfg})

    assert Server.should_audit(server, 0.10) == true
    assert {:error, :missing_orthogonal_signal} = Server.decide(server, 0.10)
    assert Process.alive?(server)
    assert Server.status(server).step_count == 0

    for _ <- 1..3 do
      assert {:ok, dec} = Server.decide(server, 0.10, so: 0.10)
      assert dec.action == :act
      assert :ok = Server.record_outcome(server, true, 4.0)
    end

    assert {:ok, halt} = Server.decide(server, 0.10, so: 0.10)
    assert halt.action == :halt
    assert halt.reason == "reserve_floor_protected"
    assert Server.status(server).reserve_intact == true

    assert :ok = Server.reset(server)
    assert Server.status(server).halted == false
    assert Server.status(server).budget == 20.0
  end

  test "supports named registration and rejects invalid config cleanly" do
    name = :"sobriety_test_#{System.unique_integer([:positive])}"
    _pid = start_supervised!({Server, name: name, budget_cap: 30.0, reserve_ratio: 0.20})
    assert Server.status(name).budget == 30.0
    assert {:error, {:invalid_config, _}} = Server.start_link(budget_cap: -5.0)
  end
end
