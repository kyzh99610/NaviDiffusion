<#
.SYNOPSIS
    Updates a NaviDiffusion folder that came from the ZIP download (run installer\update.bat).

.DESCRIPTION
    Downloads the current version from GitHub and copies its files over this folder.
      - Models, settings, pictures, trained LoRAs and the Python environments are not in the download, so they stay.
      - Your own versions of the starter wildcards, presets and poses are kept.
      - Every file that is replaced is saved first in _update_backup\. If copying fails, those files are put back.
    A git clone is left alone: use git pull there.

.PARAMETER Yes      Don't ask before updating.
.PARAMETER Force    Update even when the version number is the same.
.PARAMETER Source   A ZIP on this PC instead of the download.
#>
[CmdletBinding()]
param([switch]$Yes, [switch]$Force, [string]$Source = "")

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ROOT = (Split-Path $PSScriptRoot -Parent).TrimEnd('\')
$ZIP_URL = "https://github.com/kyzh99610/NaviDiffusion/archive/refs/heads/main.zip"
$KEEP = '^ImageGenApp\\(wildcards|presets|poses)\\'       # the user may have edited these

function Get-CopyVersion($dir) {
    $f = Join-Path $dir "ImageGenApp\VERSION"
    if (Test-Path -LiteralPath $f) { return ([IO.File]::ReadAllText($f)).Trim() }
    return "before 2026.12.31"
}
function Get-Hash($path) { return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash }

if (Test-Path -LiteralPath (Join-Path $ROOT ".git")) {
    Write-Host "This folder is a git clone. Update it with: git pull"
    exit 0
}
$running = @(Get-Process python, zluda -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith("$ROOT\", [StringComparison]::OrdinalIgnoreCase) })
if ($running.Count) {
    Write-Host "NaviDiffusion is running from this folder. Close it, then run this again." -ForegroundColor Yellow
    exit 1
}

$work = Join-Path ([IO.Path]::GetTempPath()) ("navidiffusion_update_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $work | Out-Null
$backup = $null; $done = New-Object Collections.ArrayList; $failed = $false
try {
    $zip = Join-Path $work "main.zip"
    if ($Source) { Copy-Item -LiteralPath $Source -Destination $zip }
    else {
        Write-Host "Downloading the current version from GitHub..."
        Invoke-WebRequest -Uri $ZIP_URL -OutFile $zip -UseBasicParsing
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, (Join-Path $work "x"))
    $top = @(Get-ChildItem -LiteralPath (Join-Path $work "x") -Directory)
    if ($top.Count -ne 1 -or -not (Test-Path -LiteralPath (Join-Path $top[0].FullName "ImageGenApp\app.py"))) { throw "The download is not a NaviDiffusion ZIP." }
    $new = $top[0].FullName

    $have = Get-CopyVersion $ROOT; $get = Get-CopyVersion $new
    Write-Host "This copy : $have"
    Write-Host "Available : $get"
    if ($have -eq $get -and -not $Force) { Write-Host "Already up to date." -ForegroundColor Green; return }

    $change = @(); $kept = @()
    foreach ($f in Get-ChildItem -LiteralPath $new -Recurse -File -Force) {
        $rel = $f.FullName.Substring($new.Length + 1)
        $dest = Join-Path $ROOT $rel
        $exists = Test-Path -LiteralPath $dest
        if ($exists -and (Get-Hash $dest) -eq (Get-Hash $f.FullName)) { continue }
        if ($exists -and $rel -match $KEEP) { $kept += $rel; continue }
        $change += [pscustomobject]@{ Rel = $rel; From = $f.FullName; To = $dest; Exists = $exists }
    }
    Write-Host "$($change.Count) files to update. Models, settings and pictures stay as they are."
    if (-not $change.Count) { return }
    if (-not $Yes) {
        $a = Read-Host "Update now? [Y/n]"
        if ($a -and $a.Trim().ToLower() -notin @("y", "yes")) { Write-Host "Nothing was changed."; return }
    }

    $backup = Join-Path $ROOT ("_update_backup\" + (Get-Date -Format "yyyy-MM-dd_HH-mm-ss"))
    foreach ($c in $change | Where-Object Exists) {          # all copies are safe before the first file is replaced
        $b = Join-Path $backup $c.Rel
        New-Item -ItemType Directory -Force -Path (Split-Path $b) | Out-Null
        Copy-Item -LiteralPath $c.To -Destination $b
    }
    # VERSION last: an update that was cut off (power loss) still counts as the old version and runs again
    foreach ($c in @($change | Where-Object Rel -ne "ImageGenApp\VERSION") + @($change | Where-Object Rel -eq "ImageGenApp\VERSION")) {
        New-Item -ItemType Directory -Force -Path (Split-Path $c.To) | Out-Null
        [void]$done.Add($c)
        Copy-Item -LiteralPath $c.From -Destination $c.To -Force
    }
    Write-Host "Updated to $get." -ForegroundColor Green
    if (Test-Path -LiteralPath $backup) { Write-Host "The replaced files are in $backup" }
    if ($kept.Count) { Write-Host "Kept your versions of:"; $kept | ForEach-Object { Write-Host "  $_" } }
    $rels = $change.Rel
    if ($rels -match '^ImageGenApp\\requirements') {
        Write-Host "The Python packages changed too. Run this before you start the app:" -ForegroundColor Yellow
        if (Test-Path -LiteralPath "$ROOT\python-rocm") { Write-Host "  ImageGenApp\install_rocm.bat" }
        if ((Test-Path -LiteralPath "$ROOT\python-3.12") -or (Test-Path -LiteralPath "$ROOT\python-3.10")) { Write-Host "  installer\setup.bat" }
    }
} catch {
    $failed = $true
    Write-Host "Update failed: $_" -ForegroundColor Red
    $lost = @()
    foreach ($c in $done) {                                  # put the old files back
        try {
            if ($c.Exists) { Copy-Item -LiteralPath (Join-Path $backup $c.Rel) -Destination $c.To -Force }
            elseif (Test-Path -LiteralPath $c.To) { Remove-Item -LiteralPath $c.To -Force }
        } catch {                                            # a file in use may never have been changed
            if (-not $c.Exists -or (Get-Hash $c.To) -ne (Get-Hash (Join-Path $backup $c.Rel))) { $lost += $c.Rel }
        }
    }
    if ($lost.Count) { Write-Host "These files could not be put back; copy them from ${backup}:"; $lost | ForEach-Object { Write-Host "  $_" } }
    else { Write-Host "Your copy is as it was before." }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
if ($failed) { exit 1 }
