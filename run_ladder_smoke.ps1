# Big-preset ladder smoke test (2026-12-05): each preset from scratch for 90 s with its defaults
# (SQ + 4-bit momentum + INT8 masters in pinned RAM), --aligned --pack --batch 2 --seq 1024 --accum 4 on cosmic_omni_v6.
# Samples GPU memory and free RAM every 2 s while each run is alive. Logs: ladder_<preset>.log / ladder_<preset>_mem.csv
Set-Location C:\Users\User\smol_exp\cosmic
foreach ($p in @('2b','3b','5b','6b')) {
  $args_ = "--gpu --bpe --vocab 6144 --preset $p --accum 4 --aligned --pack --batch 2 --seq 1024 --eval-examples 64 ..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt 90"
  $proc = Start-Process -FilePath .\target\release\cosmic.exe -ArgumentList $args_ -RedirectStandardOutput "ladder_$p.log" -RedirectStandardError "ladder_${p}_err.log" -NoNewWindow -PassThru
  "t,gpu_mib,free_ram_mb" | Out-File -Encoding ascii "ladder_${p}_mem.csv"
  $t0 = Get-Date
  while (-not $proc.HasExited) {
    $g = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    $r = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    "{0:N0},{1},{2}" -f ((Get-Date) - $t0).TotalSeconds, $g, $r | Out-File -Append -Encoding ascii "ladder_${p}_mem.csv"
    Start-Sleep -Seconds 2
  }
}
"DONE" | Out-File -Encoding ascii ladder_done.txt
