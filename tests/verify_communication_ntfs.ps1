# Run on a disposable elevated Windows test runner with the native Communication dependencies.
# The second user exists only for this test. It receives read access to a public control.
$ErrorActionPreference = 'Stop'
$tag = [guid]::NewGuid().ToString('N')
$user = "slai" + $tag.Substring(0, 12)
$base = Join-Path $env:ProgramData "SLAI-NTFS-$tag"
$serviceParent = Join-Path $base 'private'
$service = Join-Path $serviceParent 'service'
$probe = Join-Path $base 'probe.ps1'
$secret = ConvertTo-SecureString ([guid]::NewGuid().ToString('N') + 'Aa1!') -AsPlainText -Force
$created = $false
try {
    $account = New-LocalUser -Name $user -Password $secret -Description 'Temporary SLAI CI isolation test'
    $created = $true
    New-Item -ItemType Directory -Path $base | Out-Null
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $peerSid = $account.SID.Value
    function Set-TestAcl([string]$path, [string[]]$entries) {
        & icacls.exe $path '/inheritance:r' '/grant:r' @entries | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Could not establish test ACL' }
    }
    $trusted = @("*${sid}:(OI)(CI)F", '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-544:(OI)(CI)F')
    Set-TestAcl $base ($trusted + "*${peerSid}:(OI)(CI)RX")
    New-Item -ItemType Directory -Path $serviceParent | Out-Null
    Set-TestAcl $serviceParent $trusted
    $env:SLAI_TEST_PRIVATE_ARCHIVE = $service
    @'
import os
from pathlib import Path
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message
root = Path(os.environ['SLAI_TEST_PRIVATE_ARCHIVE'])
journal = CommunicationJournal(root, CommunicationJournal.initialize(root))
journal.add_user('reader', 'disposable-fixture-password', dict(
    agents=['sender'], sessions=['session'], kinds=['event'], classifications=['internal']))
journal.append(new_message('sender', 'recipient', 'event', {}, session_id='session'))
assert len(journal.view('reader', 'disposable-fixture-password')['records']) == 1
'@ | python -
    if ($LASTEXITCODE -ne 0) { throw 'Authorized native archive control failed' }
    $names = @(Get-ChildItem -Force -File -Recurse -LiteralPath $service | ForEach-Object FullName)
    if ($names.Count -lt 6) { throw 'Incomplete native fixture' }
    $names | Set-Content -LiteralPath (Join-Path $base 'paths.txt')
    'control' | Set-Content -LiteralPath (Join-Path $base 'control.txt')
    @'
$ErrorActionPreference = 'Stop'
try {
    if ((Get-Content -LiteralPath "$PSScriptRoot/control.txt") -ne 'control') { exit 2 }
    $expected = (Get-Content -LiteralPath "$PSScriptRoot/peer.txt")
    if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -ne $expected) { exit 3 }
    foreach ($path in Get-Content -LiteralPath "$PSScriptRoot/paths.txt") {
        foreach ($access in @([IO.FileAccess]::Read, [IO.FileAccess]::ReadWrite)) {
            try {
                $stream = [IO.File]::Open($path, [IO.FileMode]::Open, $access)
                $stream.Dispose()
                exit 4
            } catch [UnauthorizedAccessException] { }
        }
    }
    try {
        [IO.File]::WriteAllText("$PSScriptRoot/private/service/unprivileged-write", 'test')
        exit 5
    } catch [UnauthorizedAccessException] { }
    exit 0
} catch { exit 6 }
'@ | Set-Content -LiteralPath $probe
    $peerSid | Set-Content -LiteralPath (Join-Path $base 'peer.txt')
    $credential = [PSCredential]::new("$env:COMPUTERNAME\$user", $secret)
    $proc = Start-Process powershell.exe -Credential $credential -WorkingDirectory $base -PassThru -ArgumentList @(
        '-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'RemoteSigned', '-File', ('"' + $probe + '"'))
    if (-not $proc.WaitForExit(60000)) { $proc.Kill(); throw 'Probe timed out' }
    if ($proc.ExitCode -ne 0) { throw "NTFS isolation probe failed ($($proc.ExitCode))" }
} finally {
    if ($created) { Remove-LocalUser -Name $user }
    if (Test-Path -LiteralPath $base) { Remove-Item -LiteralPath $base -Force -Recurse }
    Remove-Item Env:SLAI_TEST_PRIVATE_ARCHIVE -ErrorAction SilentlyContinue
}
