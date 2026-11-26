# Day 4 experiment queue. Resumable: re-running skips finished runs.
# Run detached:  Start-Process powershell -ArgumentList '-File run_day4.ps1' -WindowStyle Hidden
Set-Location $PSScriptRoot
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$py = ".\.venv\Scripts\python.exe"
$log = "results\day4_log.txt"
$c = "--models m1 m2 m3 --coeffs 30".Split(" ")

"=== start $(Get-Date)" | Out-File $log -Append -Encoding utf8
if (-not (Test-Path data\features\ravdess_30_noisy.npz)) {
    & $py src\extract_features.py ravdess --noisy 2>&1 | Select-String "\] n=" | Out-File $log -Append -Encoding utf8
}
& $py src\train.py @c --split speaker --tag spk_paper 2>&1 | Select-String "acc=" | Out-File $log -Append -Encoding utf8
& $py src\train.py @c --improved --tag improved 2>&1 | Select-String "acc=" | Out-File $log -Append -Encoding utf8
& $py src\train.py --models m3 --coeffs 30 --improved --augment --tag improved_aug 2>&1 | Select-String "acc=" | Out-File $log -Append -Encoding utf8
& $py src\train.py --models m3 --coeffs 30 --split speaker --improved --augment --tag spk_improved_aug 2>&1 | Select-String "acc=" | Out-File $log -Append -Encoding utf8
& $py src\final_report.py 2>&1 | Out-File $log -Append -Encoding utf8
"=== done $(Get-Date)" | Out-File $log -Append -Encoding utf8
