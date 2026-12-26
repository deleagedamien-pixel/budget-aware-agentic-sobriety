# Run with: mix run examples/minimal_agent.exs
alias SobrietyController.{Config, Server}

cfg =
  Config.new(
    budget_cap: 12.0,
    reserve_ratio: 0.25,
    c_action: 1.0,
    max_crash_budget_hit: 2.0,
    mu_ref: 0.25,
    cusum_hi: 0.45
  )

{:ok, server} = Server.start_link(config: cfg)

stream = [
  {:calm, 0.90, "A", "A", 0.92},
  {:calm, 0.88, "B", "B", 0.90},
  {:crisis, 0.30, "C", "X", 0.90},
  {:crisis, 0.25, "D", "Y", 0.95},
  {:calm, 0.92, "E", "E", 0.95},
  {:calm, 0.94, "F", "F", 0.95},
  {:calm, 0.91, "G", "G", 0.92},
  {:calm, 0.91, "H", "H", 0.92},
  {:calm, 0.91, "I", "I", 0.92},
  {:calm, 0.91, "J", "J", 0.92},
  {:calm, 0.91, "K", "K", 0.92}
]

Enum.with_index(stream)
|> Enum.each(fn {{regime, gc, ga, va, vc}, step} ->
  {sp, _} = SobrietyController.llm_risk_signals!(gc)

  so =
    if Server.should_audit(server, sp),
      do:
        elem(
          SobrietyController.llm_risk_signals!(gc,
            gen_answer: ga,
            ver_answer: va,
            ver_confidence: vc
          ),
          1
        )

  {:ok, dec} = Server.decide(server, sp, so: so)

  IO.puts(
    "step=#{step} [#{regime}] -> #{dec.action} (audit=#{dec.did_audit}, budget=#{Float.round(dec.budget_remaining, 2)}, reason=#{dec.reason})"
  )

  if dec.action == :act and regime == :crisis, do: Server.record_outcome(server, true, 2.0)
end)

IO.inspect(Server.status(server), label: "Before reset")
:ok = Server.reset(server)
IO.inspect(Server.status(server), label: "After reset")
