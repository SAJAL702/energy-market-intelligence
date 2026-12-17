# Gridline | AI Powered Energy Market Forecasting and Trading Intelligence Platform

Run a local experiment with hourly demand, power prices, temperature and wind generation. The first run uses a reproducible synthetic 2025 dataset. No API key, trading connection or cloud account is required.

## Start on Windows

Double-click **Launch.cmd** and open http://127.0.0.1:8501 if the browser doesn't open. Keep the terminal open. Press Ctrl+C to stop. The launcher prefers a project .venv and can use the temporary environment prepared on this machine. If Windows clears temporary files, or on a new machine, run these commands in the project folder with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Launch.cmd
```

Select a model and evaluation window, then click **Train & evaluate**. Inspect the 24-hour forecast and compare model errors with yesterday’s benchmark. Try Flat in Trading simulator to verify that exposure and P&L go to zero. Download forecasts, evaluation rows, the ledger or the analyst report from their tabs. The report always uses default trading settings.

## Import real observations

Use **Example CSV** for the full template. Upload a complete history in the sidebar or put it in input/market.csv for the worker. Use a single bidding area and currency per file. The importer reads files you provide and does not fetch data from an exchange. Replace the file with an updated full export before each scheduled run.

| Column | Meaning |
|---|---|
| timestamp | ISO 8601 hour, preferably with Z or explicit offset. Naive timestamps are treated as UTC. |
| demand_mw | Positive hourly average electricity demand |
| price | Settlement price in one currency per MWh. Negative values are accepted. |
| temperature_c | Observed air temperature in Celsius |
| wind_mw | Nonnegative hourly average wind generation |

Supply at least 840 consecutive hours. Exact duplicates are removed. Conflicting readings, gaps, nonfinite values and partial hours stop publication. Convert local half-hour boundaries to a consistent whole-hour UTC series before import. Keep source exports separately. A successful run replaces the current readings and forecast snapshot together. The default SQLite file is data/market.sqlite. For PostgreSQL set DATABASE_URL to a dedicated empty database with table creation rights. Use one training writer at a time. The dashboard shows the last saved snapshot until refreshed.

## Run from PowerShell

Use the environment created above or set $python to the temporary interpreter shown below.

```powershell
$python = "$env:TEMP\sajal-energy-01a27efd\Scripts\python.exe"
if (Test-Path .venv\Scripts\python.exe) { $python = ".\.venv\Scripts\python.exe" }
& $python -m unittest -v test_project
& $python check_ui.py
& $python pipeline.py --csv input/market.csv --model LightGBM --days 7
& $python pipeline.py --csv input/market.csv --model Ridge --every-hours 24
```

The last command runs immediately, waits 24 hours after each attempt and repeats until stopped. Failed runs log an error and leave the previous snapshot in place. Omit --csv for demo data. A scheduled run can replace a manual dashboard run.

## Docker Compose and PostgreSQL

Copy .env.example to .env and set POSTGRES_PASSWORD to a long random alphanumeric value before first launch. Set MARKET_CSV=/app/input/market.csv for real data or leave blank for the demo. Set MODEL and INTERVAL_HOURS as desired.

```powershell
docker compose up --build -d
docker compose logs -f worker
```

Open http://127.0.0.1:8501 and reload after the worker finishes. Use docker compose down to stop services and retain the database volume. The dashboard has no authentication. Keep it local. Use a dedicated database because schema.sql creates readings and snapshot and the pipeline replaces their contents.

## Optional AI commentary

LangGraph runs the quality check, model evaluation and report in sequence. All metrics are computed in Python. Without an Ollama model the report uses calculated comparisons only. If LangGraph is missing, the same steps can run sequentially. For local Ollama install a model, for example with **ollama pull llama3.2:3b**, then set $env:OLLAMA_MODEL="llama3.2:3b" before launching and retrain. Downloads require internet and disk space. Only the summary goes to the configured Ollama endpoint. Verify generated text independently.

For Docker, set OLLAMA_MODEL=llama3.2:3b in .env and run the following before starting the worker.

```powershell
docker compose --profile ai up -d ollama
docker compose exec ollama ollama pull llama3.2:3b
docker compose --profile ai up --build -d
```

## Method and limits

- market.py builds calendar features and 24, 48 and 168-hour lags of all four series. Ridge, LightGBM and XGBoost fit separate models for price and demand. SARIMA uses a univariate (1,0,0) × (0,1,0,24) specification with up to 28 recent days. Yesterday repeats the prior 24 observations.
- Each test block spans 24 hours anchored to the last observed hour. Models refit on earlier data for every block and again for the next 24 hours. MAE averages absolute errors. RMSE gives more weight to large misses. The seasonal plots and correlations use the full observed history for exploration only.
- Spread buys one MWh when forecast minus prior-day price exceeds margin plus fee and sells one MWh for the opposite signal. Long buys every hour. Flat holds zero. Net equals signed position times realized price minus strike, less a fee per traded MWh. Drawdown measures decline from the running peak starting at zero.
- Yesterday’s price is a hypothetical strike. No executable quotes, collateral, liquidity, slippage or exchange settlement rules are modeled. Synthetic test performance cannot establish real profitability. Use a fresh holdout after tuning.

