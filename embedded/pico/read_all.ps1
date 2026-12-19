# Usage:  powershell -ExecutionPolicy Bypass -File .\read_all.ps1 COM4 exh_ram
# Reads the Pico until "ALL DONE" and saves everything to results_<tag>.txt. Stops with a clear message on port problems.
param([string]$Port = "COM4", [string]$Tag = "run")
$names = [System.IO.Ports.SerialPort]::GetPortNames()
if ($names -notcontains $Port) {
  Write-Host "Port $Port not found. Ports now: $($names -join ', '). Replug the Pico (no BOOTSEL) and use the new one."
  exit 1
}
$p = New-Object System.IO.Ports.SerialPort $Port,115200
$p.DtrEnable = $true
try { $p.Open() }
catch {
  Write-Host "Cannot open ${Port}: $($_.Exception.Message)"
  Write-Host "Close PuTTY / other PowerShell readers that use it, unplug and replug the Pico, then try again."
  exit 1
}
$all = ""
$done = $false
Write-Host "Reading $Port ... (stops by itself at ALL DONE, Ctrl+C to abort)"
try {
  while ($true) {
    $s = $p.ReadExisting()
    if ($s) { Write-Host -NoNewline $s; $all += $s }
    if ($all -match "ALL DONE") { $done = $true; break }
    Start-Sleep -Milliseconds 200
  }
}
catch {
  Write-Host "`nPort closed while reading ($($_.Exception.Message)). The Pico was probably unplugged or reset."
}
finally { if ($p.IsOpen) { $p.Close() } }
$file = "results_$Tag.txt"
($all -replace "(\r?\n){2,}", "`r`n") | Out-File -Encoding ascii $file
if ($done) { Write-Host "`nSaved $file" } else { Write-Host "`nIncomplete output saved to $file" }
