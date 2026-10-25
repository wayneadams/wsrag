$ErrorActionPreference = "Stop"

Unregister-ScheduledTask -TaskName "wsrag-sync" -Confirm:$false
Write-Output "removed wsrag-sync"
