# SobrietyController — Elixir / OTP Port

> **Status:** `experimental` — 100% behavioral parity verified against `conformance/conformance_vectors.json` (generated from `sobriety_controller.py` v3). Open to idiomatic Elixir / OTP review.

Zero-dependency Elixir port (Elixir `~> 1.18`, Erlang/OTP 27+; stdlib `JSON` in tests).

## Architecture

1. **Pure core (`SobrietyController`)** — immutable structs (`Config`, `Decision`, `OperatingEnvelopeReport`), `{:ok, decision, new_state}`, `llm_risk_signals/2`, `screen_operating_envelope/3`.
2. **Optional OTP wrapper (`SobrietyController.Server`)** — supervisable `GenServer` with synchronous `GenServer.call/2` for serialized budget accounting.

## Run Tests & Example

~~~bash
cd ports/elixir
mix test
mix run examples/minimal_agent.exs
~~~

## License

Apache-2.0 — Copyright 2026 Damien Déléage.
