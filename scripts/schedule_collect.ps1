# Run the data collector (collect.py) every day at 6 PM local time, from this PC. If the PC was asleep or off, it runs
# once the PC is back. It never wakes the PC. Set FRED_API_KEY and MACRO_DATA_DIR in .env first.
#
#   .\scripts\schedule_collect.ps1            # create or update the task
#   .\scripts\schedule_collect.ps1 -Remove    # delete it
param([switch]$Remove)
$ErrorActionPreference = "Stop"
$TaskName = "Macro Data Collector"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed '$TaskName'."
    exit 0
}

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\pythonw.exe"  # pythonw: no console window
if (-not (Test-Path $python)) { Write-Host "Not found: $python. Create the .venv and install requirements.txt."; exit 1 }

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $TaskName -Force -Settings $settings `
    -Description "Saves FRED data to the private macro archive, daily" `
    -Action (New-ScheduledTaskAction -Execute $python -Argument "scripts\collect.py" -WorkingDirectory $root) `
    -Trigger (New-ScheduledTaskTrigger -Daily -At "6:00 PM") | Out-Null
Write-Host "Scheduled '$TaskName' daily at 6:00 PM local time."
