$ErrorActionPreference='Stop'
Get-Content 'E:\z-home\z-agent\ops\wrx80\gpu_policy.json' -Raw
Get-WinEvent -LogName System -FilterXPath '*[System[EventRecordID=1292984]]' | Select-Object RecordId,ProviderName,Id,TimeCreated,Message | ConvertTo-Json -Compress
