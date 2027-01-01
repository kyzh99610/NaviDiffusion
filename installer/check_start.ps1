<#
.SYNOPSIS
    Starts an installed copy through its real launch.bat and waits for the page. Exit code 0 = it opened.
.DESCRIPTION
    Run it on a copy made by installer\setup.bat before every release: the test suite runs on a normal Python, and setup.bat installs a
    portable one that looks for files elsewhere. Release 2026.12.31 passed every test and never opened there (engineering log 78).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installer\check_start.ps1 -LaunchArgs "--cpu"
#>
param(
    [string]$Repo = (Split-Path $PSScriptRoot -Parent),
    [string]$LaunchArgs = "",
    [int]$Port = 7971,
    [int]$Seconds = 180
)
$log = Join-Path ([IO.Path]::GetTempPath()) "navi_check_start_$Port.log"
$url = "http://127.0.0.1:$Port/"
$bat = Join-Path $Repo "ImageGenApp\launch.bat"
$app = Start-Process cmd.exe -ArgumentList "/d /c `"`"$bat`" $LaunchArgs --port $Port --no-browser --no-pause > `"$log`" 2>&1`"" -PassThru -WindowStyle Hidden
$null = $app.Handle
$watch = [Diagnostics.Stopwatch]::StartNew()
$page = ""
while ($watch.Elapsed.TotalSeconds -lt $Seconds -and -not $app.HasExited) {
    try { $page = (Invoke-WebRequest $url -TimeoutSec 5 -UseBasicParsing).Content; break } catch { Start-Sleep -Seconds 1 }
}
$took = [int]$watch.Elapsed.TotalSeconds
if (-not $app.HasExited) { & taskkill.exe /F /T /PID $app.Id | Out-Null }
Get-Content $log -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -Last 25
if ($page -match "NaviDiffusion") { Write-Host "OK: the page opened after $took s"; exit 0 }
Write-Host "FAILED: no page after $took s"
exit 1
