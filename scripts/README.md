# Scripts

- **refresh.ps1** — Runs the headless refresh (fetch data, export PNGs). Used by Task Scheduler or manually.
- **collect.py** — Saves every FRED series, every published version of the ones that get revised, Fed funds futures prices and Kalshi's Fed quotes to the private archive outside the repo. Safe to run twice.
- **schedule_collect.ps1** — Adds the Windows task that runs the collector daily at 6 PM (see SCHEDULE.md).
- **schedule_brief.ps1** — Adds the Windows task that starts the emailed Macro Brief at 5 AM Eastern (see SCHEDULE.md).
