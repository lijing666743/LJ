[CmdletBinding()]
param(
    [ValidateSet('Watch', 'Pause', 'Resume', 'Inspect')][string]$Mode = 'Inspect',
    [string]$PlanPath
)

# Operational scheduling only. This file never imports the training package,
# changes a checkpoint/configuration, launches a trainer, or terminates a process.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:NightWorkspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..')).TrimEnd('\')

function Initialize-NightNative {
    if ('DlrNightNative.Api' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
namespace DlrNightNative {
    public static class Api {
        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern bool CloseHandle(IntPtr handle);
        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern bool GetProcessTimes(IntPtr handle, out long created, out long exited,
                                                  out long kernel, out long user);
        [DllImport("ntdll.dll")]
        public static extern int NtSuspendProcess(IntPtr handle);
        [DllImport("ntdll.dll")]
        public static extern int NtResumeProcess(IntPtr handle);
        public static long[] Times(int pid) {
            IntPtr h = OpenProcess(0x1000, false, pid);
            if (h == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
            try {
                long c,e,k,u;
                if (!GetProcessTimes(h, out c, out e, out k, out u))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                return new long[] { DateTime.FromFileTimeUtc(c).Ticks, k+u };
            } finally { CloseHandle(h); }
        }
        public static int Suspend(int pid, long expectedCreationTicks) { return Change(pid, expectedCreationTicks, true); }
        public static int Resume(int pid, long expectedCreationTicks) { return Change(pid, expectedCreationTicks, false); }
        private static int Change(int pid, long expectedCreationTicks, bool suspend) {
            IntPtr h = OpenProcess(0x1800, false, pid);
            if (h == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
            try {
                long c,e,k,u;
                if (!GetProcessTimes(h, out c, out e, out k, out u))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                if (DateTime.FromFileTimeUtc(c).Ticks != expectedCreationTicks)
                    throw new InvalidOperationException("PID creation identity differs on the exact native action handle.");
                return suspend ? NtSuspendProcess(h) : NtResumeProcess(h);
            }
            finally { CloseHandle(h); }
        }
    }
}
'@ | Out-Null
}

function Resolve-NightPath([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { throw 'An explicit workspace path is required.' }
    if (![IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $script:NightWorkspace $Path }
    $full = [IO.Path]::GetFullPath($Path)
    if (!$full.StartsWith($script:NightWorkspace + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Night-window path is outside the workspace: $full"
    }
    $relative = $full.Substring($script:NightWorkspace.Length + 1)
    if (@($relative.Split('\') | Where-Object { $_ -in @('.agents', 'knowledge', '.git', '.codex', '.aws') }).Count) {
        throw "Night-window path enters a protected directory: $full"
    }
    # Do not allow a junction/symlink to redirect writes outside the reviewed tree.
    $candidate = $full
    while ($candidate.Length -gt $script:NightWorkspace.Length) {
        if (Test-Path -LiteralPath $candidate) {
            $item = Get-Item -LiteralPath $candidate -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Night-window path uses a reparse point: $candidate"
            }
        }
        $candidate = [IO.Path]::GetDirectoryName($candidate)
    }
    return $full
}

function Read-NightJson([string]$Path) {
    return (Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json)
}

function Convert-NightTimestamp($Value) {
    # PowerShell 7 auto-converts ISO JSON timestamps to DateTime. Casting such
    # a UTC DateTime to string first would drop its zone and shift it by the
    # host offset, so preserve the typed Kind through DateTimeOffset instead.
    if ($Value -is [DateTimeOffset]) { return $Value }
    if ($Value -is [DateTime]) {
        if ($Value.Kind -eq [DateTimeKind]::Unspecified) { throw 'Night-window timestamps require an explicit time zone.' }
        return [DateTimeOffset]::new($Value)
    }
    if ([string]$Value -notmatch '(Z|[+-]\d{2}:\d{2})$') { throw 'Night-window timestamps require an explicit time zone.' }
    return [DateTimeOffset]::Parse([string]$Value, [Globalization.CultureInfo]::InvariantCulture)
}

function Read-NightPlan([string]$Path) {
    $resolved = Resolve-NightPath $Path
    $raw = Read-NightJson $resolved
    foreach ($field in @('root_pid', 'root_start_time_utc_ticks', 'expected_command_fragment',
                         'pause_at', 'resume_at', 'audit_directory', 'campaign_state_path')) {
        if (!$raw.PSObject.Properties[$field]) { throw "Night-window plan is missing $field" }
    }
    if ([int]$raw.root_pid -le 0 -or [int]$raw.root_pid -eq $PID) { throw 'Unsafe root PID.' }
    if ([long]$raw.root_start_time_utc_ticks -le 0) { throw 'Creation time is required to reject reused PIDs.' }
    if ([string]$raw.expected_command_fragment -eq '' -or ([string]$raw.expected_command_fragment).Length -lt 8) {
        throw 'A specific command fragment is required.'
    }
    $pauseAt = Convert-NightTimestamp $raw.pause_at
    $resumeAt = Convert-NightTimestamp $raw.resume_at
    if ($resumeAt -le $pauseAt) { throw 'Resume time must follow pause time.' }
    $audit = Resolve-NightPath ([string]$raw.audit_directory)
    $campaign = Resolve-NightPath ([string]$raw.campaign_state_path)
    if ($campaign.StartsWith($audit + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The night controller must have a separate audit directory.'
    }
    return [pscustomobject]@{
        path = $resolved; sha256 = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
        root_pid = [int]$raw.root_pid; root_start_time_utc_ticks = [long]$raw.root_start_time_utc_ticks
        expected_command_fragment = [string]$raw.expected_command_fragment
        pause_at = $pauseAt; resume_at = $resumeAt; audit_directory = $audit; campaign_state_path = $campaign
    }
}

function Get-NightClockPhase($Plan, [DateTimeOffset]$Now = [DateTimeOffset]::UtcNow) {
    if ($Now -lt $Plan.pause_at) { return 'before_pause' }
    if ($Now -lt $Plan.resume_at) { return 'quiet_window' }
    return 'after_resume'
}

function Get-NightProcessTable {
    # ParentProcessId is used only together with a verified creation-time identity.
    return @(Get-CimInstance -ClassName Win32_Process -ErrorAction Stop |
        Select-Object ProcessId, ParentProcessId, CommandLine)
}

function Get-NightProcessIdentity([int]$ProcessId, $Table = $null) {
    Initialize-NightNative
    if ($null -eq $Table) { $Table = Get-NightProcessTable }
    $row = @($Table | Where-Object { [int]$_.ProcessId -eq $ProcessId })
    if ($row.Count -ne 1) { throw "Process PID $ProcessId is absent or ambiguous." }
    $times = [DlrNightNative.Api]::Times($ProcessId)
    return [pscustomobject]@{
        pid = $ProcessId; parent_pid = [int]$row[0].ParentProcessId
        start_time_utc_ticks = [long]$times[0]; command_line = [string]$row[0].CommandLine
        cpu_ticks = [long]$times[1]
    }
}

function Assert-NightRootIdentity($Plan) {
    $identity = Get-NightProcessIdentity $Plan.root_pid
    if ($identity.start_time_utc_ticks -ne $Plan.root_start_time_utc_ticks -or
        $identity.command_line.IndexOf($Plan.expected_command_fragment, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
        throw 'Root PID creation time or command differs; refusing a reused/unrelated process.'
    }
    return $identity
}

function Assert-NightRecordedIdentity($Record) {
    $identity = Get-NightProcessIdentity ([int]$Record.pid)
    if ($identity.start_time_utc_ticks -ne [long]$Record.start_time_utc_ticks -or
        $identity.command_line -cne [string]$Record.command_line) {
        throw "PID $($Record.pid) identity changed; refusing a reused/unrelated process."
    }
    return $identity
}

function Get-NightTree($RootIdentity) {
    $table = Get-NightProcessTable
    $identities = @($RootIdentity)
    $seen = @{}; $seen[[int]$RootIdentity.pid] = $true
    for ($offset = 0; $offset -lt $identities.Count; $offset++) {
        $parent = $identities[$offset]
        foreach ($row in @($table | Where-Object { [int]$_.ParentProcessId -eq [int]$parent.pid })) {
            $childPid = [int]$row.ProcessId
            if ($seen.ContainsKey($childPid)) { continue }
            try { $child = Get-NightProcessIdentity $childPid $table }
            catch {
                if (!(Get-Process -Id $childPid -ErrorAction SilentlyContinue)) { continue }
                throw
            }
            if ($child.start_time_utc_ticks -lt $parent.start_time_utc_ticks) {
                # CIM retains an exited parent's numeric PID on surviving
                # orphans. An older process cannot be this new parent's child;
                # exclude its entire branch rather than touching an unrelated
                # process or failing the authorized root's quiet window.
                continue
            }
            $seen[$childPid] = $true
            $identities += $child
        }
    }
    return $identities
}

function Write-NightState($Plan, $State) {
    $State.last_observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    $path = Join-Path $Plan.audit_directory 'night_state.json'
    $temporary = Join-Path $Plan.audit_directory ("night_state.$PID.tmp")
    [IO.File]::WriteAllText($temporary, ($State | ConvertTo-Json -Depth 12) + [Environment]::NewLine,
                           (New-Object Text.UTF8Encoding $false))
    if (Test-Path -LiteralPath $path) {
        # An explicit backup path avoids PowerShell's null-to-empty-string
        # marshalling difference between .NET Framework and .NET versions.
        [IO.File]::Replace($temporary, $path, (Join-Path $Plan.audit_directory 'night_state.previous.json'), $true)
    }
    else { [IO.File]::Move($temporary, $path) }
}

function Read-OrCreateNightState($Plan) {
    $path = Join-Path $Plan.audit_directory 'night_state.json'
    if (Test-Path -LiteralPath $path) {
        $state = Read-NightJson $path
        if ($state.schema -ne 'd_route_encoder_lr_night_window.v1' -or $state.plan_sha256 -ne $Plan.sha256) {
            throw 'Existing night state belongs to a different plan; refusing overwrite.'
        }
        return $state
    }
    $state = [pscustomobject]@{
        schema = 'd_route_encoder_lr_night_window.v1'; plan_sha256 = $Plan.sha256
        phase = 'ready'; controller_pid = $PID; pause_at = $Plan.pause_at.ToString('o')
        resume_at = $Plan.resume_at.ToString('o'); root_pid = $Plan.root_pid
        root_start_time_utc_ticks = $Plan.root_start_time_utc_ticks
        processes = @(); paused_at_utc = $null; resumed_at_utc = $null
        error = $null; last_observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        scope = 'Existing process memory only; no trainer launch, checkpoint/config/source change, or process termination.'
    }
    Write-NightState $Plan $state
    return $state
}

function Get-NightCampaignTerminal($Plan) {
    $campaign = Read-NightJson $Plan.campaign_state_path
    if ([string]$campaign.status -in @('completed', 'failed')) { return [string]$campaign.status }
    return $null
}

function Test-NightCpuStopped([int]$ProcessId) {
    $first = [DlrNightNative.Api]::Times($ProcessId)
    Start-Sleep -Milliseconds 200
    $second = [DlrNightNative.Api]::Times($ProcessId)
    return ($first[0] -eq $second[0] -and $first[1] -eq $second[1])
}

function Test-NightProcessAbsent([int]$ProcessId) {
    # Absence is confirmed through the same host CIM surface; a sandbox's empty
    # Get-Process result is not accepted as proof that a host process exited.
    return @((Get-NightProcessTable) | Where-Object { [int]$_.ProcessId -eq $ProcessId }).Count -eq 0
}

function Invoke-NightPause($Plan, $State) {
    if ((Get-NightClockPhase $Plan) -eq 'before_pause') { throw 'Pause is not due yet.' }
    if ($State.phase -in @('resumed', 'not_needed_completed', 'not_needed_failed')) { return $State }
    if ($State.phase -eq 'paused') {
        foreach ($record in @($State.processes)) {
            if ($record.not_owned_exited) { continue }
            $null = Assert-NightRecordedIdentity $record
            if (!$record.suspended_by_controller -or $record.resumed) { throw 'Paused-state ownership receipt differs.' }
        }
        return $State
    }
    if ($State.phase -notin @('ready', 'watch_waiting')) {
        throw 'Partial/ambiguous earlier pause requires inspection; it will not be blindly suspended again.'
    }
    $terminal = Get-NightCampaignTerminal $Plan
    if ($terminal) {
        $State.phase = "not_needed_$terminal"
        Write-NightState $Plan $State
        return $State
    }
    $root = Assert-NightRootIdentity $Plan
    $State.phase = 'pausing'
    Write-NightState $Plan $State
    # Freeze the supervisor first, preventing it from launching the next stage.
    # Descendants are enumerated again after each pass to cover child-spawn races.
    $queue = @($root)
    for ($round = 0; $round -lt 10; $round++) {
        foreach ($identity in @($queue)) {
            if (@($State.processes | Where-Object { $_.pid -eq $identity.pid }).Count) { continue }
            $record = [pscustomobject]@{
                pid = [int]$identity.pid; parent_pid = [int]$identity.parent_pid
                start_time_utc_ticks = [long]$identity.start_time_utc_ticks
                command_line = [string]$identity.command_line
                suspend_intent = $true; suspended_by_controller = $false; suspend_ntstatus = $null
                suspend_verified_cpu_stopped = $false; suspended_at_utc = $null
                resumed = $false; resume_ntstatus = $null; resumed_at_utc = $null
                not_owned_exited = $false
            }
            $State.processes = @($State.processes) + @($record)
            Write-NightState $Plan $State
            try {
                $null = Assert-NightRecordedIdentity $record
                $status = [DlrNightNative.Api]::Suspend([int]$record.pid, [long]$record.start_time_utc_ticks)
            } catch {
                if ($record.pid -ne $Plan.root_pid -and (Test-NightProcessAbsent ([int]$record.pid))) {
                    $record.not_owned_exited = $true
                    Write-NightState $Plan $State
                    continue
                }
                throw
            }
            if ($status -lt 0 -and $record.pid -ne $Plan.root_pid -and (Test-NightProcessAbsent ([int]$record.pid))) {
                $record.not_owned_exited = $true
                $record.suspend_ntstatus = $status
                Write-NightState $Plan $State
                continue
            }
            if ($status -lt 0) { throw "NtSuspendProcess PID $($record.pid) returned $status" }
            $record.suspend_ntstatus = $status
            $record.suspended_by_controller = $true
            $record.suspended_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            # Write ownership immediately. A crash between the OS call and this
            # receipt is intentionally treated as ambiguous on a later takeover.
            Write-NightState $Plan $State
            $record.suspend_verified_cpu_stopped = Test-NightCpuStopped ([int]$record.pid)
            if (!$record.suspend_verified_cpu_stopped) { throw "PID $($record.pid) CPU time advanced after suspension." }
            Write-NightState $Plan $State
        }
        $null = Assert-NightRootIdentity $Plan
        $tree = @(Get-NightTree $root)
        $queue = @($tree | Where-Object {
            $candidatePid = $_.pid
            !@($State.processes | Where-Object { $_.pid -eq $candidatePid }).Count
        })
        if (!$queue.Count) {
            $State.phase = 'paused'
            $State.paused_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            Write-NightState $Plan $State
            return $State
        }
    }
    throw 'Process tree continued growing after ten freeze passes; inspect retained ownership receipts.'
}

function Invoke-NightResume($Plan, $State) {
    if ((Get-NightClockPhase $Plan) -ne 'after_resume') { throw 'Resume is forbidden before the authorized morning time.' }
    if ($State.phase -in @('resumed', 'not_needed_completed', 'not_needed_failed')) { return $State }
    if (!$State.processes.Count) { throw 'There are no owned suspended processes to resume.' }
    # Never act on a reused PID. Validate every receipt before resuming any process.
    $null = Assert-NightRootIdentity $Plan
    foreach ($record in @($State.processes)) {
        if ($record.not_owned_exited) { continue }
        if (!$record.suspended_by_controller) { throw 'Ambiguous suspend intent has no ownership receipt; inspect before recovery.' }
        $null = Assert-NightRecordedIdentity $record
    }
    $State.phase = 'resuming'
    Write-NightState $Plan $State
    $reverse = @($State.processes)
    [array]::Reverse($reverse)
    foreach ($record in $reverse) {
        if ($record.not_owned_exited) { continue }
        if ($record.resumed) { continue }
        $null = Assert-NightRecordedIdentity $record
        $status = [DlrNightNative.Api]::Resume([int]$record.pid, [long]$record.start_time_utc_ticks)
        if ($status -lt 0) { throw "NtResumeProcess PID $($record.pid) returned $status" }
        $record.resume_ntstatus = $status
        $record.resumed = $true
        $record.resumed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        Write-NightState $Plan $State
    }
    $State.phase = 'resumed'
    $State.resumed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    Write-NightState $Plan $State
    return $State
}

function Invoke-NightWindow([string]$RequestedMode, [string]$Path) {
    $plan = Read-NightPlan $Path
    Initialize-NightNative
    if ($RequestedMode -eq 'Inspect') {
        $path = Join-Path $plan.audit_directory 'night_state.json'
        if (Test-Path -LiteralPath $path) { return Read-NightJson $path }
        return [pscustomobject]@{ phase = 'not_started'; clock_phase = Get-NightClockPhase $plan; root_pid = $plan.root_pid }
    }
    $null = New-Item -ItemType Directory -Path $plan.audit_directory -Force
    # Existence is not ownership: the exclusive live handle is the unique lock.
    $lock = [IO.File]::Open((Join-Path $plan.audit_directory 'controller.lock'),
                           [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    $state = $null
    try {
        $state = Read-OrCreateNightState $plan
        $state.controller_pid = $PID
        if ($RequestedMode -eq 'Pause') { return Invoke-NightPause $plan $state }
        if ($RequestedMode -eq 'Resume') { return Invoke-NightResume $plan $state }
        if ($RequestedMode -ne 'Watch') { throw "Unknown controller mode: $RequestedMode" }
        if ($state.phase -eq 'failed') { throw 'Previous operation failed; inspect receipts instead of blind automatic retry.' }
        while ($state.phase -notin @('resumed', 'not_needed_completed', 'not_needed_failed')) {
            $clockPhase = Get-NightClockPhase $plan
            if ($state.phase -eq 'paused') {
                if ($clockPhase -eq 'after_resume') { $state = Invoke-NightResume $plan $state; break }
            } elseif ($clockPhase -eq 'before_pause') {
                $terminal = Get-NightCampaignTerminal $plan
                if ($terminal) {
                    $state.phase = "not_needed_$terminal"
                    Write-NightState $plan $state
                    break
                }
                $null = Assert-NightRootIdentity $plan
                $state.phase = 'watch_waiting'
                Write-NightState $plan $state
            } elseif ($clockPhase -eq 'quiet_window') {
                $state = Invoke-NightPause $plan $state
            } else {
                throw 'Pause deadline was missed without a verified pause receipt; cannot claim the quiet window was enforced.'
            }
            $deadline = if ($state.phase -eq 'paused') { $plan.resume_at } else { $plan.pause_at }
            $seconds = ($deadline - [DateTimeOffset]::UtcNow).TotalSeconds
            if ($seconds -gt 0) { Start-Sleep -Milliseconds ([int][Math]::Min(15000, [Math]::Max(50, $seconds * 1000))) }
        }
        return $state
    } catch {
        if ($null -ne $state) {
            $state.phase = 'failed'
            $state.error = $_.Exception.Message
            Write-NightState $plan $state
        }
        throw
    } finally { $lock.Dispose() }
}

if ($MyInvocation.InvocationName -ne '.') {
    if ([string]::IsNullOrWhiteSpace($PlanPath)) { throw '-PlanPath is required.' }
    Invoke-NightWindow $Mode $PlanPath | ConvertTo-Json -Depth 12
}
