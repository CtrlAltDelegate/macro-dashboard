# Scheduled refresh (Windows Task Scheduler)

Tue/Fri **7:00 AM local time**: re-fetch FRED + market data, recompute charts, export PNGs to `exports/YYYY-MM-DD/` and `exports/latest/`.

## One-time setup

1. **Ensure refresh works manually**
   - Open PowerShell, go to project root: `cd "C:\Users\...\macro-dashboard"`.
   - Run: `python refresh.py` (or `.\scripts\refresh.ps1`).
   - Check that `exports\latest\` contains the nine PNGs.

2. **Create the scheduled task**

   - Press **Win + R**, type `taskschd.msc`, Enter.
   - **Task Scheduler Library** → right‑click → **Create Task** (not “Create Basic Task” so we can set weekly + multiple days).

   **General**
   - Name: `Macro Dashboard Refresh`
   - Description: `Tue/Fri 7 AM – fetch data, export charts to exports\latest and exports\YYYY-MM-DD`
   - “Run whether user is logged on or not” or “Run only when user is logged on” (your choice).
   - ✅ Run with highest privileges (optional; usually not needed).

   **Triggers**
   - **New** → “On a schedule” → **Weekly**.
   - Start: pick a date (e.g. today); time **7:00:00 AM**.
   - Recur every **1** week.
   - ✅ **Tuesday** and **Friday** (check both).
   - OK.

   **Actions**
   - **New** → Action: **Start a program**.
   - Program/script:
     ```text
     powershell.exe
     ```
   - Add arguments:
     ```text
     -NoProfile -ExecutionPolicy Bypass -File "C:\Users\<You>\OneDrive\Desktop\Projects\macro-dashboard\scripts\refresh.ps1"
     ```
     (Replace `<You>` with your Windows username, or use the full path to `macro-dashboard`.)

   - Start in (optional but recommended):
     ```text
     C:\Users\<You>\OneDrive\Desktop\Projects\macro-dashboard
     ```
   - OK.

   **Conditions**
   - Uncheck “Start the task only if the computer is on AC power” if you want it to run on battery.
   - “Wake the computer to run this task” is optional.

   **Settings**
   - Allow task to be run on demand: ✅ (so you can run it manually).
   - If the task fails, restart every: e.g. 5 minutes, 3 times (optional).

3. **Test**
   - In Task Scheduler, right‑click **Macro Dashboard Refresh** → **Run**.
   - Check `exports\latest\` and `exports\YYYY-MM-DD\` for new PNGs.

## Alternative: run the .bat

If you prefer a batch file as the task action:

- Program/script: `C:\Users\<You>\OneDrive\Desktop\Projects\macro-dashboard\scripts\run_refresh.bat`
- Add arguments: (leave empty)
- Start in: `C:\Users\<You>\OneDrive\Desktop\Projects\macro-dashboard`

## Output locations

| Path | Contents |
|------|----------|
| `exports\latest\` | Latest run: `01_global_liquidity.png` through `09_net_liquidity.png` (see `EXPORT_NAMES` in `refresh.py`) |
| `exports\YYYY-MM-DD\` | Same nine files, dated for that run (e.g. `2026-02-28`) |

## Changing the schedule

Edit the task in Task Scheduler → **Triggers** → change days or time. To use a different lookback for the refresh, edit `refresh.py` and change the default in `run_refresh(lookback="5y")`, or pass it when running manually: `python refresh.py 10y`.

# Emailed Macro Brief (GitHub Actions, Mon/Wed/Fri)

`.github/workflows/brief.yml` runs `send_brief.py` in the cloud every Mon/Wed/Fri. GitHub's own schedule runs hours
late, so for 5 AM Eastern something else has to start it (step 4 below); GitHub's schedule is the backup. An edition is
sent only once, whichever starts first. The email body holds the whole brief as text: interpretation
first, then the strongest and weakest parts of the stock market and what the Fed says it plans, the watchlist, what moved since the previous edition, and headlines. The PDF with charts is attached.
Each edition records what it reported (in the GitHub Actions cache), so the next one shows only what is new; if that
record is missing, typical release delays are used instead. Readings that could not be downloaded are named under
"Missing data"; if FRED is down entirely, no email goes out and the run fails.
Subject: `[Macro Brief] YYYY-MM-DD - Macro Risk NN/100 (Zone)`.

## One-time setup

1. **Gmail App Password**: Google Account → Security → 2-Step Verification (must be on) → App passwords →
   create one named "Macro Brief". Copy the 16-character password.
2. **Repo secrets**: GitHub repo → Settings → Secrets and variables → Actions → New repository secret:
   - `FRED_API_KEY`
   - `CLAUDE_API_KEY` (optional; without it the email has no AI section)
   - `SMTP_USER`: the Gmail address that sends
   - `SMTP_PASSWORD`: the App Password from step 1
   - `BRIEF_TO`: where the brief goes
   - `WATCHLIST` (optional): extra tickers to track, e.g. `AAPL=Apple, MSFT=Microsoft`. Price moves only; never put
     holdings here. As a secret it stays out of this public repo, and dry runs leave it out of their public output.
3. **Test**: Actions tab → macro-brief → Run workflow. Tick "dry run" to build without sending and download
   the `.eml` from the run's artifacts, or leave it unticked to send a real email now.
4. **Start it on time**: with the [GitHub CLI](https://cli.github.com/) installed and signed in (`gh auth login`), run
   `.\scripts\schedule_brief.ps1`. It adds a Windows task that starts the brief at 5 AM Eastern. The PC may be asleep
   (if Windows allows wake timers) but not shut down, and you must be signed in to Windows. If the PC is off, the backup
   sends the brief later that day. `-Remove` deletes the task. Any other scheduler works too: have it run
   `gh workflow run brief.yml --ref main -f scheduled=true`, or the equivalent GitHub API call.

Locally: `python send_brief.py --dry-run` writes `exports/brief/<date>.eml` and `.html` (needs the same
variables in `.env`; SMTP ones only when actually sending).

To change the time, edit `schedule_brief.ps1` and run it again. To change the days, also edit the `cron` line in `brief.yml`
and `BRIEF_DAYS` in `brief_content.py`. Note: GitHub disables scheduled
workflows in repos with no activity for 60 days; re-enable from the Actions tab if that happens.

# Data archive (Windows Task Scheduler, daily 6 PM)

`scripts/collect.py` saves every FRED series in `config.py` to `macro.db`, a private SQLite file. It is needed because
FRED serves only about three years of the ICE credit spreads and replaces revised numbers. A changed value adds a row;
nothing is overwritten.

For eight series that get revised (jobs, normal unemployment, inflation, GDP, permits and claims), it also keeps every version FRED has published,
in the `vintages` table, so backtests see only what was known at the time.

It also saves the market prices behind the Scenarios tab: 13 monthly Fed funds futures contracts from Yahoo, and every open
Fed market on Kalshi (public prices, no account). Kalshi quotes can't be downloaded later, so a missed day stays missing. The
S&P 500's daily closes are saved too, for the Fed model. No other Yahoo prices are archived.

Last, it saves Fed forecasts 30, 7 and 1 days before each decision: the model, its benchmark, futures and Kalshi. They can never be edited.
If the PC is off or a source is down for that whole day (Eastern time), the forecast is recorded as `missed` and never filled in. The day after
a decision, the result is saved and the forecasts are scored.

1. In `.env`, set `FRED_API_KEY` and `MACRO_DATA_DIR` (a full path outside this repo; the job refuses one inside it).
   Avoid synced folders such as OneDrive, which can corrupt an open database. Optionally set `MACRO_BACKUP_DIR` for a
   weekly copy (the last 8 are kept).
2. Run `python scripts/collect.py` once. The first run saves each series' full history.
3. Run `.\scripts\schedule_collect.ps1` to run it daily. It does not wake the PC: a missed run starts once the PC is
   back on. You must be signed in. `-Remove` deletes the task.

**Once a year,** when the Fed publishes the next year's dates, add them to `data/fomc_calendar.csv` from
[its calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm). A test fails when fewer than two dates are left.

FRED series, futures, Kalshi, vintages, stocks, outcomes, forecasts and backups are each recorded in the `job_runs` table: `ok`, `partial` (some series failed) or `failed`. The archive is for
personal use on this machine; ICE's terms do not allow republishing its data, so never commit or share it.

## Your positions for the stress tests (optional)

The Scenarios tab stress-tests a reference basket until you add your own positions. To do that, create `holdings.csv` in your
`MACRO_DATA_DIR` folder, **never in this public repo**. These positions are made up:

```
ticker,type,quantity,multiplier,right,strike,expiry,implied_vol
KO,stock,100,,,,,
VTI,etf,40,,,,,
BTC,crypto,0.1,,,,,
SPY,option,2,100,put,600,2027-06-18,0.22
,cash,10000,,,,,
```

- `type` is stock, etf, crypto, option or cash. `ticker` is the Yahoo Finance symbol; for an option, the stock or fund it is on.
- `quantity` is shares, coins, contracts, or dollars of cash. Use a negative number for a short position.
- The last five columns are for options. `implied_vol` is a decimal, so 0.22 means 22%; your broker shows it. `multiplier` is 100 if left blank.
- Reload the dashboard after saving. Rows it can't use are listed by row number.

Positions appear only in the Stress Tests section. They are never sent to the AI, or put in the PDF, chart images, the emailed brief or logs. Ticker
symbols, but not quantities, are sent to Yahoo Finance to look up prices. Other devices on your network can usually open a running dashboard, so
to keep it to this computer, start it with `streamlit run app.py --server.address localhost`.

The scenarios are in [scenarios.yaml](scenarios.yaml). That file is public, so keep positions out of it.
