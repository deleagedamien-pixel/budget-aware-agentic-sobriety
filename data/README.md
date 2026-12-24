# Benchmark Data Provenance & Licensing

This folder contains the static CSV datasets required to reproduce Suites 2 and 3 completely offline (zero API keys, zero network calls).

## 1. Real Economic & Financial Time Series (Suite 2)
Seven public time series from the Federal Reserve Bank of St. Louis (**FRED**, https://fred.stlouisfed.org):

- `GDPC1.csv` — Real Gross Domestic Product (Quarterly)
- `UNRATE.csv` — Unemployment Rate (Monthly)
- `CPIAUCSL.csv` — Consumer Price Index for All Urban Consumers (Monthly)
- `INDPRO.csv` — Industrial Production Index (Monthly)
- `FEDFUNDS.csv` — Federal Funds Effective Rate (Monthly)
- `NASDAQCOM.csv` — NASDAQ Composite Index (Daily, aggregated to weekly close)
- `VIXCLS.csv` — CBOE Volatility Index (Daily, aggregated to weekly close)

## 2. Real Frontier LLM Inference Traces (Suite 3)
Three per-model v2 item-level CSV files from the **Metacognitive Profile Atlas v2** (CC BY 4.0):

- **Citation:** Cacioli, J. P. (2026). *The Metacognitive Profile Atlas: Domain-level confidence discrimination in 33 frontier LLMs on MMLU.* arXiv:2605.06673v2.
- **Source Repository:** https://github.com/synthiumjp/metacognitive-profile-atlas (`data/raw/`)
- **Files included (contents unmodified):**
  - `llm_openai_gpt54_nano.csv` — `openai/gpt-5.4-nano-2026-03-17` (`n = 1,500`)
  - `llm_anthropic_claude_opus45.csv` — `anthropic/claude-opus-4-5@20251101` (`n = 1,500`)
  - `llm_google_gemini31_pro.csv` — `google/gemini-3.1-pro-preview` (`n = 1,346`)
