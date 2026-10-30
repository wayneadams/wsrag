$ErrorActionPreference = "Stop"

$action = New-ScheduledTaskAction -Execute "C:\Users\Administrator\workspace\rag-src\scripts\sync.cmd"
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 15) `
    -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6)
Register-ScheduledTask `
    -TaskName "wsrag-sync" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Incremental sync for the local workspace retrieval index, every 15 minutes" `
    -Force | Out-Null

Write-Output "registered wsrag-sync every 15 minutes"
