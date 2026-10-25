$ErrorActionPreference = "Stop"

$action = New-ScheduledTaskAction -Execute "C:\Users\Administrator\workspace\rag-src\scripts\sync.cmd"
$trigger = New-ScheduledTaskTrigger -Daily -At 3:00am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask `
    -TaskName "wsrag-sync" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Incremental sync for the local workspace retrieval index" `
    -Force | Out-Null

Write-Output "registered wsrag-sync at 03:00 daily"
