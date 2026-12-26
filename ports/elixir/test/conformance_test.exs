defmodule SobrietyController.ConformanceTest do
  use ExUnit.Case, async: true

  alias SobrietyController.{Config, OperatingEnvelopeReport}

  @vectors Path.expand("../../../conformance/conformance_vectors.json", __DIR__)
           |> File.read!()
           |> JSON.decode!()
  @tol @vectors["float_tolerance"]
  @actions %{"ACT" => :act, "ABSTAIN" => :abstain, "HALT" => :halt}
  @envelopes %{
    "THREE_INVARIANTS_VALID" => :three_invariants_valid,
    "USE_FULL_ORTHOGONAL_AUDIT" => :use_full_orthogonal_audit,
    "VERIFIER_CORRELATED_USE_PRIMARY_OR_ORACLE" => :verifier_correlated_use_primary_or_oracle,
    "USE_STATELESS_SELECTIVE_PREDICTION" => :use_stateless_selective_prediction
  }

  test "Config defaults match Python" do
    actual = Map.from_struct(%Config{})

    for {k, exp} <- @vectors["config_defaults"] do
      val = Map.fetch!(actual, String.to_existing_atom(k))
      if is_float(exp), do: assert_close(val, exp, k), else: assert(val == exp, k)
    end
  end

  test "config validation rejects invalid configs" do
    for tc <- @vectors["config_validation_cases"] do
      ov = atomize(tc["config"])
      assert {:error, _} = SobrietyController.new(ov), tc["name"]
      assert_raise ArgumentError, fn -> SobrietyController.new!(ov) end
    end
  end

  test "llm_risk_signals matches vectors" do
    for tc <- @vectors["llm_risk_signals_cases"] do
      i = tc["input"]

      opts = [
        gen_answer: i["gen_answer"],
        ver_answer: i["ver_answer"],
        ver_confidence: i["ver_confidence"],
        confidence_scale: i["confidence_scale"]
      ]

      if tc["expect_error"] do
        assert {:error, _} = SobrietyController.llm_risk_signals(i["gen_confidence"], opts),
               tc["name"]

        assert_raise ArgumentError, fn ->
          SobrietyController.llm_risk_signals!(i["gen_confidence"], opts)
        end
      else
        assert {:ok, {sp, so}} = SobrietyController.llm_risk_signals(i["gen_confidence"], opts)
        assert_close(sp, tc["expected"]["sp"], tc["name"])

        if is_nil(tc["expected"]["so"]),
          do: assert(is_nil(so)),
          else: assert_close(so, tc["expected"]["so"], tc["name"])
      end
    end
  end

  test "screen_operating_envelope matches vectors" do
    for tc <- @vectors["screen_operating_envelope_cases"] do
      i = tc["input"]
      e = tc["expected"]

      r =
        SobrietyController.screen_operating_envelope(i["auroc_prim"], i["error_corr"],
          has_temporal_drift: i["has_temporal_drift"],
          min_auroc_for_lazy: i["min_auroc_for_lazy"],
          max_error_corr: i["max_error_corr"]
        )

      assert r.status == Map.fetch!(@envelopes, e["status"]), tc["name"]
      assert r.use_orthogonal_verifier == e["use_orthogonal_verifier"], tc["name"]
      assert r.lazy_gating_allowed == e["lazy_gating_allowed"], tc["name"]
      assert r.use_temporal_cusum == e["use_temporal_cusum"], tc["name"]
      assert_close(r.auroc_prim, e["auroc_prim"], tc["name"])
      assert_close(r.error_corr, e["error_corr"], tc["name"])
      assert r.rationale == e["rationale"], tc["name"]

      assert OperatingEnvelopeReport.controller_flags(r) == atomize(e["controller_flags"]),
             tc["name"]
    end
  end

  for scen <- @vectors["controller_scenarios"] do
    @scen scen

    test "scenario: #{scen["name"]}" do
      ctrl = SobrietyController.new!(atomize(@scen["config"]))

      assert_status(
        SobrietyController.status(ctrl),
        @scen["initial_status"],
        "#{@scen["name"]}:init"
      )

      Enum.reduce(Enum.with_index(@scen["events"]), ctrl, fn {ev, idx}, acc ->
        ctx = "#{@scen["name"]}[#{idx}]"

        case ev["op"] do
          "step" ->
            assert SobrietyController.should_audit(acc, ev["sp"]) == ev["expected_should_audit"],
                   ctx

            assert {:ok, dec, next} =
                     SobrietyController.decide(acc, ev["sp"],
                       so: ev["so"],
                       act_cost: ev["act_cost"]
                     ),
                   ctx

            assert_dec(dec, ev["expected_decision"], ctx)
            assert_status(SobrietyController.status(next), ev["expected_status"], ctx)
            next

          "decide_missing_so" ->
            assert SobrietyController.should_audit(acc, ev["sp"]) == ev["expected_should_audit"],
                   ctx

            assert {:error, :missing_orthogonal_signal} =
                     SobrietyController.decide(acc, ev["sp"]),
                   ctx

            assert_raise ArgumentError, fn -> SobrietyController.decide!(acc, ev["sp"]) end
            assert_status(SobrietyController.status(acc), ev["expected_status"], ctx)
            acc

          "record_outcome" ->
            next = SobrietyController.record_outcome(acc, ev["is_crash"], ev["crash_budget_hit"])
            assert_status(SobrietyController.status(next), ev["expected_status"], ctx)
            next

          "reset" ->
            next = SobrietyController.reset(acc)
            assert_status(SobrietyController.status(next), ev["expected_status"], ctx)
            next
        end
      end)
    end
  end

  defp assert_dec(d, e, ctx) do
    assert d.action == Map.fetch!(@actions, e["action"]), ctx
    assert d.reliable == e["reliable"], ctx
    assert d.did_audit == e["did_audit"], ctx
    assert_close(d.ctrl_cost, e["ctrl_cost"], ctx)
    assert_close(d.signal, e["signal"], ctx)
    assert_close(d.cusum, e["cusum"], ctx)
    assert_close(d.budget_remaining, e["budget_remaining"], ctx)
    assert d.reason == e["reason"], ctx
  end

  defp assert_status(act, exp, ctx) do
    for {k, e} <- exp do
      a = Map.fetch!(act, String.to_existing_atom(k))
      if is_float(e), do: assert_close(a, e, "#{ctx}.#{k}"), else: assert(a == e, "#{ctx}.#{k}")
    end
  end

  defp assert_close(a, e, ctx) do
    assert is_float(a), "#{ctx}: not float #{inspect(a)}"
    diff = abs(a - e * 1.0)
    assert diff <= @tol, "#{ctx}: #{a} vs #{e} (diff=#{diff})"
  end

  defp atomize(m), do: Map.new(m, fn {k, v} -> {String.to_existing_atom(k), v} end)
end
