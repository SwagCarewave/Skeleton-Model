# Hibernates the laptop once no training, evaluation or rendering process has run for a few minutes.
$log = 'C:\Skeleton-Model\outputs\auto_hibernate.log'
$pattern = 'train\.py|evaluate\.py|realtime\.py|visualize_holdout\.py'
$idleChecks = 0
"$(Get-Date) watching" | Out-File -Append -Encoding utf8 $log
while ($idleChecks -lt 6) {
    Start-Sleep -Seconds 30
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $pattern })
    if ($busy.Count -gt 0) { $idleChecks = 0 } else { $idleChecks++ }
}
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'keep_awake\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
"$(Get-Date) no work for 3 minutes, hibernating" | Out-File -Append -Encoding utf8 $log
shutdown /h
