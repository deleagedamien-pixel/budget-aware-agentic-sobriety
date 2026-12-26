defmodule SobrietyController.MixProject do
  use Mix.Project

  def project do
    [
      app: :sobriety_controller,
      version: "3.0.0",
      elixir: "~> 1.18",
      start_permanent: Mix.env() == :prod,
      deps: deps()
    ]
  end

  def application do
    [extra_applications: [:logger]]
  end

  # Zero external dependencies (runtime and tests; uses Elixir 1.18+ stdlib JSON).
  defp deps, do: []
end
