$ErrorActionPreference='Stop'
$e=Get-WinEvent -LogName System -FilterXPath '*[System[EventRecordID=1292984]]'
$e.ToXml()
