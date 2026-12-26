# Start the emailed Macro Brief on time, from this PC.
#
# GitHub starts scheduled workflows hours late, but starts them right away when asked. This registers a Windows
# scheduled task that asks at 5 AM Eastern every Mon/Wed/Fri. GitHub's own schedule stays on as the backup; whichever
# comes second sees that the edition already went out and stops.
#
#   .\scripts\schedule_brief.ps1            # create or update the task (needs the GitHub CLI, signed in)
#   .\scripts\schedule_brief.ps1 -Remove    # delete it
#   .\scripts\schedule_brief.ps1 -Trigger   # what the task runs: ask GitHub to send the current edition
param([switch]$Trigger, [switch]$Remove)
$ErrorActionPreference = "Stop"
$TaskName = "Macro Brief Trigger"
$Repo = "CtrlAltDelegate/macro-dashboard"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed '$TaskName'."
    exit 0
}

$gh = Get-Command gh -ErrorAction SilentlyContinue
if (-not $gh) { Write-Host "GitHub CLI (gh) not found. Install it, then run: gh auth login"; exit 1 }

if ($Trigger) {
    # The network can take a moment to come back after the PC wakes
    foreach ($attempt in 1..5) {
        & $gh.Source workflow run brief.yml --repo $Repo --ref main -f scheduled=true
        if ($LASTEXITCODE -eq 0) { exit 0 }
        if ($attempt -lt 5) { Start-Sleep -Seconds 60 }
    }
    exit 1
}

# 5 AM Eastern in this PC's time zone. US zones change clocks together, so this holds all year.
$eastern = [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
$fiveAm = [DateTime]::SpecifyKind((Get-Date).Date.AddHours(5), "Unspecified")
$at = [TimeZoneInfo]::ConvertTime($fiveAm, $eastern, [TimeZoneInfo]::Local)

$arguments = '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Trigger' -f $PSCommandPath
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Force -Settings $settings `
    -Description "Asks GitHub to send the Macro Brief at 5 AM Eastern, Mon/Wed/Fri" `
    -Action (New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments) `
    -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Wednesday, Friday -At $at) | Out-Null
Write-Host ("Scheduled '{0}' for {1:h:mm tt} local time, Mon/Wed/Fri." -f $TaskName, $at)
