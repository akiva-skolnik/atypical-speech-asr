# Read files from a phone connected by USB in "File transfer" mode (MTP), without adb or developer options.
# Used by tools/phone_sync.py.
#   powershell -File tools/mtp.ps1 list "<path>"                  -> JSON list of names in that folder
#   powershell -File tools/mtp.ps1 copy "<path>" "<dest>" [names]  -> copies those files (all if none) into <dest>
# <path> is relative to the phone's internal storage, e.g. "Android\data\org.atypicalspeech.voice\files\recordings".
param([string]$cmd, [string]$path, [string]$dest, [string[]]$names)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$shell = New-Object -ComObject Shell.Application

function Get-Storage {
    # A portable device under "This PC" whose first folder is its storage ("Phone" / "Internal storage").
    foreach ($dev in $shell.Namespace(17).Items()) {
        if ($dev.Path -notlike "::*") { continue }
        $f = $dev.GetFolder
        if ($null -eq $f) { continue }
        foreach ($s in $f.Items()) { if ($s.IsFolder) { return $s.GetFolder } }
    }
    throw "No phone in File transfer mode found (unlock it and choose 'File transfer' in the USB notification)."
}

function Get-Folder([string]$p) {
    $f = Get-Storage
    foreach ($part in ($p -split '[\\/]' | Where-Object { $_ })) {
        $next = $null
        foreach ($i in $f.Items()) { if ($i.Name -eq $part) { $next = $i; break } }
        if ($null -eq $next) { throw "Not found on phone: $p (at '$part')" }
        $f = $next.GetFolder
    }
    return $f
}

$folder = Get-Folder $path
if ($cmd -eq "list") {
    $out = @()
    foreach ($i in $folder.Items()) { $out += $i.Name }
    ConvertTo-Json -InputObject $out -Compress
}
elseif ($cmd -eq "copy") {
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    $target = $shell.Namespace((Resolve-Path $dest).Path)
    $want = @{}
    foreach ($n in $names) { $want[$n] = $true }
    $copied = 0
    foreach ($i in $folder.Items()) {
        if ($want.Count -gt 0 -and -not $want.ContainsKey($i.Name)) { continue }
        $file = Join-Path $dest $i.Name
        if (Test-Path $file) { Remove-Item $file -Force }
        $target.CopyHere($i, 4 + 16 + 1024)   # no progress UI, yes to all, no error UI
        # CopyHere returns before the copy ends: wait until the file is there and its size stops changing.
        $last = -1
        for ($t = 0; $t -lt 600; $t++) {
            Start-Sleep -Milliseconds 100
            if (Test-Path $file) {
                $len = (Get-Item $file).Length
                if ($len -eq $last -and $len -gt 0) { break }
                $last = $len
            }
        }
        $copied++
    }
    Write-Output $copied
}
else { throw "usage: mtp.ps1 list|copy <path> [dest] [names...]" }
