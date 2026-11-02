[CmdletBinding()]
param([string]$EvidenceDirectory)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
. (Join-Path $workspace 'src/training/d_lr_night_window.ps1')
if (!$EvidenceDirectory) {
    $EvidenceDirectory = Join-Path $workspace ('logs/engineering/d_lr_night_window_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss'))
}
$EvidenceDirectory = Resolve-NightPath $EvidenceDirectory
$null = New-Item -ItemType Directory -Path $EvidenceDirectory -Force
$script:NightTestChecks = New-Object 'System.Collections.Generic.List[string]'
$script:OwnedFixtureIdentities = @()

function Assert-NightTest([bool]$Condition, [string]$Name) {
    if (!$Condition) { throw "ASSERTION FAILED: $Name" }
    $script:NightTestChecks.Add($Name)
}

function Assert-NightThrows([scriptblock]$Action, [string]$Name) {
    $thrown = $false
    try { & $Action | Out-Null } catch { $thrown = $true }
    Assert-NightTest $thrown $Name
}

function Write-NightTestJson([string]$Path, $Value) {
    [IO.File]::WriteAllText($Path, ($Value | ConvertTo-Json -Depth 15), (New-Object Text.UTF8Encoding $false))
}

function New-NightTestPlan([string]$Name, $Identity, [DateTimeOffset]$PauseAt, [DateTimeOffset]$ResumeAt) {
    $audit = Join-Path $EvidenceDirectory $Name
    $null = New-Item -ItemType Directory -Path $audit -Force
    $path = Join-Path $audit 'plan.json'
    $data = [pscustomobject]@{
        root_pid = $Identity.pid; root_start_time_utc_ticks = $Identity.start_time_utc_ticks
        expected_command_fragment = $parentScript; pause_at = $PauseAt.ToString('o')
        resume_at = $ResumeAt.ToString('o'); audit_directory = $audit
        campaign_state_path = $campaignState
    }
    Write-NightTestJson $path $data
    return $path
}

function Read-NightCounter([string]$Path) {
    for ($retry = 0; $retry -lt 20; $retry++) {
        try { return [IO.File]::ReadAllLines($Path).Count }
        catch { Start-Sleep -Milliseconds 20 }
    }
    throw "Cannot read fixture counter: $Path"
}

$parentScript = Join-Path $EvidenceDirectory 'parent_counter.ps1'
$childScript = Join-Path $EvidenceDirectory 'child_counter.ps1'
$parentCounter = Join-Path $EvidenceDirectory 'parent_counter.txt'
$childCounter = Join-Path $EvidenceDirectory 'child_counter.txt'
$childPidFile = Join-Path $EvidenceDirectory 'child_pid.txt'
$campaignState = Join-Path $EvidenceDirectory 'fixture_campaign.json'
$shellPath = (Get-Command powershell.exe -ErrorAction Stop).Source
$fixture = $null
$status = 'FAIL'
$errorText = $null
try {
    # Real fixture processes, isolated from the D-LR trainer and its supervisor.
    [IO.File]::WriteAllText($childScript, @'
param([string]$CounterPath)
while (!(Test-Path -LiteralPath ($CounterPath + '.stop'))) {
    [IO.File]::AppendAllText($CounterPath, "child`n")
    Start-Sleep -Milliseconds 80
}
'@)
    [IO.File]::WriteAllText($parentScript, @'
param([string]$ChildScript, [string]$ParentCounter, [string]$ChildCounter, [string]$ChildPidPath)
$shellPath = (Get-Command powershell.exe).Source
$child = Start-Process -FilePath $shellPath -WindowStyle Hidden -PassThru -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $ChildScript + '"'),
    '-CounterPath', ('"' + $ChildCounter + '"'))
[IO.File]::WriteAllText($ChildPidPath, [string]$child.Id)
while ($true) {
    [IO.File]::AppendAllText($ParentCounter, "parent`n")
    Start-Sleep -Milliseconds 80
}
'@)
    Write-NightTestJson $campaignState @{ status = 'running'; fixture = $true }
    $fixture = Start-Process -FilePath $shellPath -WindowStyle Hidden -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $parentScript + '"'),
        '-ChildScript', ('"' + $childScript + '"'), '-ParentCounter', ('"' + $parentCounter + '"'),
        '-ChildCounter', ('"' + $childCounter + '"'), '-ChildPidPath', ('"' + $childPidFile + '"'))
    $script:OwnedFixtureIdentities = @([pscustomobject]@{
        pid = $fixture.Id; start_time_utc_ticks = $fixture.StartTime.ToUniversalTime().Ticks
    })
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(20)
    while (!(Test-Path -LiteralPath $childCounter)) {
        if ([DateTimeOffset]::UtcNow -gt $deadline) { throw 'Fixture failed to start its child.' }
        Start-Sleep -Milliseconds 100
    }
    $childFixture = Get-Process -Id ([int][IO.File]::ReadAllText($childPidFile))
    $script:OwnedFixtureIdentities += [pscustomobject]@{
        pid = $childFixture.Id; start_time_utc_ticks = $childFixture.StartTime.ToUniversalTime().Ticks
    }
    $root = Get-NightProcessIdentity $fixture.Id
    $script:OwnedFixtureIdentities = @(Get-NightTree $root)
    $expectedProcessCount = $script:OwnedFixtureIdentities.Count
    Assert-NightTest ($expectedProcessCount -ge 2 -and $fixture.Id -in $script:OwnedFixtureIdentities.pid -and $childFixture.Id -in $script:OwnedFixtureIdentities.pid) 'CIM tree finds the real parent and child including their console helpers'
    Assert-NightTest ($root.start_time_utc_ticks -eq $fixture.StartTime.ToUniversalTime().Ticks) 'Native creation ticks match Get-Process UTC ticks exactly'
    $clockPlan = [pscustomobject]@{
        pause_at = [DateTimeOffset]::Parse('2026-10-24T22:59:55+08:00')
        resume_at = [DateTimeOffset]::Parse('2026-10-25T05:30:00+08:00')
    }
    Assert-NightTest ((Get-NightClockPhase $clockPlan ([DateTimeOffset]::Parse('2026-10-24T22:59:54.999+08:00'))) -eq 'before_pause') 'No suspension before the planned cutoff'
    Assert-NightTest ((Get-NightClockPhase $clockPlan ([DateTimeOffset]::Parse('2026-10-24T23:00:00+08:00'))) -eq 'quiet_window') 'Beijing 23:00 is inside the quiet window'
    Assert-NightTest ((Get-NightClockPhase $clockPlan ([DateTimeOffset]::Parse('2026-10-25T05:29:59.999+08:00'))) -eq 'quiet_window') 'No resume just before Beijing 05:30'
    Assert-NightTest ((Get-NightClockPhase $clockPlan ([DateTimeOffset]::Parse('2026-10-25T05:30:00+08:00'))) -eq 'after_resume') 'Resume admitted exactly at Beijing 05:30'
    $isoTimes = '{"utc":"2026-10-24T15:00:00Z","beijing":"2026-10-24T23:00:00+08:00"}' | ConvertFrom-Json
    Assert-NightTest ((Convert-NightTimestamp $isoTimes.utc).UtcTicks -eq (Convert-NightTimestamp $isoTimes.beijing).UtcTicks) 'UTC Z and Beijing offset JSON timestamps retain the same absolute instant'
    Assert-NightThrows { Convert-NightTimestamp '2026-10-24T23:00:00' } 'Ambiguous timezone-free plan time is rejected'
    Assert-NightThrows { Resolve-NightPath 'D:/outside_workspace/file.json' } 'Workspace escape is rejected'
    Assert-NightThrows { Resolve-NightPath '.agents/forbidden.json' } 'Protected path is rejected'

    $earlyPlanPath = New-NightTestPlan 'early_rejection' $root ([DateTimeOffset]::UtcNow.AddMinutes(2)) ([DateTimeOffset]::UtcNow.AddMinutes(3))
    Assert-NightThrows { Invoke-NightWindow 'Pause' $earlyPlanPath } 'Early pause is refused without suspending the fixture'
    $wrongIdentity = [pscustomobject]@{ pid = $root.pid; start_time_utc_ticks = $root.start_time_utc_ticks + 1 }
    $wrongPath = New-NightTestPlan 'wrong_identity' $wrongIdentity ([DateTimeOffset]::UtcNow.AddSeconds(-1)) ([DateTimeOffset]::UtcNow.AddMinutes(1))
    Assert-NightThrows { Invoke-NightWindow 'Pause' $wrongPath } 'Reused PID or wrong creation time is refused before acting'
    Assert-NightThrows { [DlrNightNative.Api]::Suspend($root.pid, ($root.start_time_utc_ticks + 1)) } 'Exact native action handle independently rejects a wrong creation identity'
    $before = Read-NightCounter $parentCounter
    Start-Sleep -Milliseconds 250
    Assert-NightTest ((Read-NightCounter $parentCounter) -gt $before) 'Rejected controls leave the real fixture running'

    $resumeAt = [DateTimeOffset]::UtcNow.AddSeconds(9)
    $planPath = New-NightTestPlan 'pause_resume' $root ([DateTimeOffset]::UtcNow.AddSeconds(-1)) $resumeAt
    $state = Invoke-NightWindow 'Pause' $planPath
    Assert-NightTest ($state.phase -eq 'paused' -and $state.processes.Count -eq $expectedProcessCount) 'Real parent child and console helpers are suspended and individually journaled'
    Assert-NightTest (@($state.processes | Where-Object { !$_.suspended_by_controller -or !$_.suspend_verified_cpu_stopped }).Count -eq 0) 'Both native suspend statuses and CPU freeze checks passed'
    $parentStopped = Read-NightCounter $parentCounter
    $childStopped = Read-NightCounter $childCounter
    Start-Sleep -Milliseconds 600
    Assert-NightTest ((Read-NightCounter $parentCounter) -eq $parentStopped -and (Read-NightCounter $childCounter) -eq $childStopped) 'Both actual counters stop during the quiet window'
    $again = Invoke-NightWindow 'Pause' $planPath
    Assert-NightTest ($again.phase -eq 'paused' -and $again.processes.Count -eq $expectedProcessCount) 'Repeated pause is idempotent and does not add suspension counts'
    $plan = Read-NightPlan $planPath
    Assert-NightThrows { Invoke-NightResume $plan $again } 'Early resume is refused while the real processes remain suspended'
    $held = [IO.File]::Open((Join-Path $plan.audit_directory 'controller.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    try {
        Assert-NightThrows { Invoke-NightWindow 'Pause' $planPath } 'A live exclusive lock rejects a duplicate controller'
        $inspected = Invoke-NightWindow 'Inspect' $planPath
        Assert-NightTest ($inspected.phase -eq 'paused') 'Inspect reads state without taking or disrupting the live lock'
    } finally { $held.Dispose() }
    # A fresh Watch invocation takes over saved paused-state receipts; it does
    # not create new processes or re-suspend the original ones.
    $recovered = Invoke-NightWindow 'Watch' $planPath
    Assert-NightTest ($recovered.phase -eq 'resumed') 'Saved paused state is adopted and resumed by a later Watch invocation'
    Assert-NightTest ([DateTimeOffset]::Parse($recovered.resumed_at_utc) -ge $resumeAt) 'Actual resume timestamp respects the authorized deadline'
    Start-Sleep -Milliseconds 350
    Assert-NightTest ((Read-NightCounter $parentCounter) -gt $parentStopped -and (Read-NightCounter $childCounter) -gt $childStopped) 'Both original PIDs make real progress after resume'
    Assert-NightTest (@($recovered.processes | Where-Object { !$_.resumed -or $_.resume_ntstatus -ne 0 }).Count -eq 0) 'Every original process has a successful per-process resume receipt'
    $againResume = Invoke-NightWindow 'Resume' $planPath
    Assert-NightTest ($againResume.phase -eq 'resumed') 'Repeated resume is idempotent'
    Assert-NightTest ((Get-NightProcessIdentity $root.pid).start_time_utc_ticks -eq $root.start_time_utc_ticks) 'Root identity is unchanged across pause and resume'

    $watchPause = [DateTimeOffset]::UtcNow.AddSeconds(2)
    $watchResume = $watchPause.AddSeconds(5)
    $watchPath = New-NightTestPlan 'scheduled_watch' $root $watchPause $watchResume
    $watched = Invoke-NightWindow 'Watch' $watchPath
    Assert-NightTest ($watched.phase -eq 'resumed' -and $watched.processes.Count -eq $expectedProcessCount) 'Watch performs a complete scheduled parent-child pause and resume'
    Assert-NightTest ([DateTimeOffset]::Parse($watched.paused_at_utc) -ge $watchPause -and [DateTimeOffset]::Parse($watched.resumed_at_utc) -ge $watchResume) 'Watch actual pause and resume times never precede their boundaries'

    # Reproduce a child naturally exiting between the tree snapshot and its
    # native action, without killing or replacing any production process.
    $script:NightExitChildId = $childFixture.Id
    $script:NightExitInjected = $false
    $script:NightOriginalRecordedIdentity = (Get-Command Assert-NightRecordedIdentity).ScriptBlock
    function Assert-NightRecordedIdentity($Record) {
        if ($Record.pid -eq $script:NightExitChildId -and !$script:NightExitInjected) {
            $script:NightExitInjected = $true
            [IO.File]::WriteAllText(($childCounter + '.stop'), 'request natural fixture exit')
            $childFixture.WaitForExit(3000) | Out-Null
        }
        & $script:NightOriginalRecordedIdentity $Record
    }
    try {
        $exitResumeAt = [DateTimeOffset]::UtcNow.AddSeconds(8)
        $exitPath = New-NightTestPlan 'natural_child_exit' $root ([DateTimeOffset]::UtcNow.AddSeconds(-1)) $exitResumeAt
        $exitedState = Invoke-NightWindow 'Pause' $exitPath
        Assert-NightTest ($exitedState.phase -eq 'paused' -and @($exitedState.processes | Where-Object { $_.pid -eq $childFixture.Id -and $_.not_owned_exited -and !$_.suspended_by_controller }).Count -eq 1) 'A naturally exited child receives a non-owned exit receipt and does not strand the supervisor'
        $exitAgain = Invoke-NightWindow 'Pause' $exitPath
        Assert-NightTest ($exitAgain.phase -eq 'paused') 'Idempotent pause skips the naturally exited non-owned child'
        $exitRecovered = Invoke-NightWindow 'Watch' $exitPath
        Assert-NightTest ($exitRecovered.phase -eq 'resumed' -and @($exitRecovered.processes | Where-Object { !$_.not_owned_exited -and !$_.resumed }).Count -eq 0) 'Morning resume restores every owned process while skipping the naturally exited child'
    } finally {
        Set-Item -Path Function:Assert-NightRecordedIdentity -Value $script:NightOriginalRecordedIdentity
    }

    Write-NightTestJson $campaignState @{ status = 'completed'; fixture = $true }
    $completedPath = New-NightTestPlan 'completed_noop' $root ([DateTimeOffset]::UtcNow.AddSeconds(-1)) ([DateTimeOffset]::UtcNow.AddMinutes(1))
    $completed = Invoke-NightWindow 'Watch' $completedPath
    Assert-NightTest ($completed.phase -eq 'not_needed_completed' -and $completed.processes.Count -eq 0) 'Already completed campaign exits without any process action'
    $status = 'PASS'
} catch { $errorText = $_.ToString(); throw }
finally {
    # Only processes created above can be touched by test cleanup. Identity
    # comparison protects against PID reuse even if a fixture exited early.
    foreach ($owned in @($script:OwnedFixtureIdentities | Sort-Object pid -Descending)) {
        try {
            $actualProcess = Get-Process -Id ([int]$owned.pid) -ErrorAction Stop
            if ($actualProcess.StartTime.ToUniversalTime().Ticks -ne [long]$owned.start_time_utc_ticks) { continue }
            if ('DlrNightNative.Api' -as [type]) {
                [void][DlrNightNative.Api]::Resume([int]$owned.pid, [long]$owned.start_time_utc_ticks)
            }
            Stop-Process -Id ([int]$owned.pid) -ErrorAction Stop
        } catch { }
    }
    $report = [pscustomobject]@{
        schema = 'd_route_encoder_lr_night_window_tests.v1'; status = $status
        completed_at_utc = [DateTimeOffset]::UtcNow.ToString('o'); checks = @($script:NightTestChecks.ToArray())
        check_count = $script:NightTestChecks.Count; error = $errorText
        only_engineering_parent_child_pids = @($script:OwnedFixtureIdentities | Select-Object pid, start_time_utc_ticks)
        production_campaign_touched = $false
    }
    Write-NightTestJson (Join-Path $EvidenceDirectory 'test_validation.json') $report
    $report | ConvertTo-Json -Depth 8
}
