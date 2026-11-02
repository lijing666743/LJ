#requires -Version 5.1
[CmdletBinding()]
param()

# Independent operational probe only. This never reads a training model,
# modifies scientific Python/configuration, or controls the real campaign.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$controller = Join-Path $workspace 'src/training/d_lr_night_window.ps1'
. $controller

function Assert-CudaProbe([bool]$Condition, [string]$Message) {
    if (!$Condition) { throw $Message }
}

function Read-CudaProbeRows([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { return @() }
    $rows = @()
    foreach ($line in @([IO.File]::ReadAllLines($Path))) {
        if (![string]::IsNullOrWhiteSpace($line)) { $rows += ($line | ConvertFrom-Json) }
    }
    return $rows
}

function Wait-CudaProbeRows([string]$Path, [int]$Minimum, [int]$TimeoutSeconds) {
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        try {
            $rows = @(Read-CudaProbeRows $Path)
            if ($rows.Count -ge $Minimum) { return $rows }
        } catch {
            # The worker may currently be appending its single line; retry.
        }
        Start-Sleep -Milliseconds 100
    } while ([DateTimeOffset]::UtcNow -lt $deadline)
    throw "CUDA probe did not reach $Minimum records within $TimeoutSeconds seconds."
}

$tag = [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssfff') + '_' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$testRoot = Join-Path $workspace ('logs/engineering/d_lr_night_window_cuda_' + $tag)
$null = New-Item -ItemType Directory -Path $testRoot
$workerPath = Join-Path $testRoot 'cuda_probe_program.txt'
$recordsPath = Join-Path $testRoot 'cuda_probe_records.jsonl'
$stopPath = Join-Path $testRoot 'probe_stop.request'
$planPath = Join-Path $testRoot 'probe_plan.json'
$campaignPath = Join-Path $testRoot 'independent_probe_state.json'
$auditPath = Join-Path $testRoot 'night_controller'
$proofPath = Join-Path $testRoot 'validation.json'
$utf8 = New-Object Text.UTF8Encoding $false
$workerProgram = @'
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

torch.set_num_threads(1)
if not torch.cuda.is_available():
    raise RuntimeError("Independent CUDA night-window probe requires actual CUDA")
records, stop = Path(sys.argv[1]), Path(sys.argv[2])
ones = torch.ones(256, dtype=torch.float32, device="cuda")
for iteration in range(3000):
    if stop.exists():
        break
    scalar = iteration % 128
    result = (ones * scalar).sum()
    torch.cuda.synchronize()
    observed, expected = float(result.item()), float(256 * scalar)
    if not math.isfinite(observed) or observed != expected:
        raise RuntimeError("CUDA arithmetic changed across the operational pause")
    row = {"pid": os.getpid(), "iteration": iteration, "observed": observed,
           "expected": expected, "finite": True, "device": str(ones.device)}
    with records.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    time.sleep(0.1)
else:
    raise RuntimeError("Independent probe stop was not requested within its bound")
print("Independent CUDA probe exited normally", flush=True)
'@
[IO.File]::WriteAllText($workerPath, $workerProgram, $utf8)
[IO.File]::WriteAllText($campaignPath, '{"status":"running","scope":"independent_cuda_engineering_probe"}', $utf8)
$worker = $null
$identity = $null
$plan = $null
$paused = $false
$restored = $false
$proof = [ordered]@{
    schema = 'd_route_encoder_lr_night_window_cuda_test.v1'
    status = 'RUNNING'; test_directory = $testRoot
    production_campaign_controlled = $false; training_started = $false
    model_loaded = $false; scientific_python_or_configuration_modified = $false
    simulated_window_only = $true
    claim_boundary = 'Short independent CUDA process test; this is not evidence that the production 23:00/05:30 window has occurred.'
}
try {
    $freeMemory = @(& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    Assert-CudaProbe ($LASTEXITCODE -eq 0 -and $freeMemory.Count -eq 1) 'Unable to verify free GPU memory before independent CUDA probe.'
    $freeMiB = [int]([string]$freeMemory[0]).Trim()
    Assert-CudaProbe ($freeMiB -ge 512) 'Less than 512 MiB free GPU memory; independent CUDA probe will not start.'
    $proof.free_gpu_mib_before_probe = $freeMiB
    $worker = Start-Process -FilePath 'D:/Miniconda/python.exe' -ArgumentList @(
        '-u', '-B', '-X', 'utf8', ('"' + $workerPath + '"'),
        ('"' + $recordsPath + '"'), ('"' + $stopPath + '"')
    ) -WorkingDirectory $workspace -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $testRoot 'worker_stdout.log') `
        -RedirectStandardError (Join-Path $testRoot 'worker_stderr.log')
    $initialRows = @(Wait-CudaProbeRows $recordsPath 3 60)
    $identity = Get-NightProcessIdentity ([int]$worker.Id)
    Assert-CudaProbe ($identity.command_line.IndexOf($workerPath, [StringComparison]::OrdinalIgnoreCase) -ge 0) 'Probe command identity does not match its unique source.'
    $now = [DateTimeOffset]::UtcNow
    $rawPlan = [ordered]@{
        root_pid = [int]$identity.pid; root_start_time_utc_ticks = [long]$identity.start_time_utc_ticks
        expected_command_fragment = $workerPath
        pause_at = $now.AddSeconds(-1).ToString('o'); resume_at = $now.AddSeconds(15).ToString('o')
        audit_directory = $auditPath; campaign_state_path = $campaignPath
    }
    [IO.File]::WriteAllText($planPath, ($rawPlan | ConvertTo-Json -Depth 8), $utf8)
    $plan = Read-NightPlan $planPath
    $state = Invoke-NightWindow -RequestedMode 'Pause' -Path $planPath
    Assert-CudaProbe ($state.phase -eq 'paused') 'Independent CUDA probe did not reach paused state.'
    $paused = $true
    $processRecords = @($state.processes)
    Assert-CudaProbe ($processRecords.Count -ge 1 -and $processRecords.Count -le 2) 'Unexpected process count in independent CUDA probe.'
    Assert-CudaProbe ([int]$state.processes[0].pid -eq [int]$worker.Id) 'Controller receipt is not for the independent probe.'
    foreach ($record in $processRecords) {
        if ([int]$record.pid -ne [int]$worker.Id) {
            Assert-CudaProbe ([int]$record.parent_pid -eq [int]$worker.Id -and
                [string]$record.command_line -match '\\conhost\.exe\s') 'Unexpected descendant outside the independent probe console.'
        }
        Assert-CudaProbe ([bool]$record.suspended_by_controller) 'No successful suspend ownership receipt.'
        Assert-CudaProbe ([bool]$record.suspend_verified_cpu_stopped) 'Controller did not verify stopped CPU time.'
    }
    $pausedHash = (Get-FileHash -LiteralPath $recordsPath -Algorithm SHA256).Hash
    $cpuBefore = [DlrNightNative.Api]::Times([int]$worker.Id)
    $pausedRows = @(Read-CudaProbeRows $recordsPath)
    Start-Sleep -Milliseconds 600
    $cpuAfter = [DlrNightNative.Api]::Times([int]$worker.Id)
    Assert-CudaProbe ($cpuBefore[0] -eq $cpuAfter[0] -and $cpuBefore[1] -eq $cpuAfter[1]) 'CPU work continued during independent pause.'
    Assert-CudaProbe ($pausedHash -ceq (Get-FileHash -LiteralPath $recordsPath -Algorithm SHA256).Hash) 'Probe records changed during independent pause.'
    $again = Invoke-NightWindow -RequestedMode 'Pause' -Path $planPath
    Assert-CudaProbe ($again.phase -eq 'paused' -and @($again.processes).Count -eq $processRecords.Count) 'Repeated pause is not idempotent.'
    $earlyResumeRejected = $false
    try { $null = Invoke-NightWindow -RequestedMode 'Resume' -Path $planPath }
    catch {
        if ($_.Exception.Message -notlike '*before the authorized morning time*') { throw }
        $earlyResumeRejected = $true
    }
    Assert-CudaProbe $earlyResumeRejected 'Early resume was not rejected.'
    Assert-CudaProbe ($pausedHash -ceq (Get-FileHash -LiteralPath $recordsPath -Algorithm SHA256).Hash) 'Early-resume rejection allowed CUDA output to advance.'
    while ([DateTimeOffset]::UtcNow -lt $plan.resume_at) { Start-Sleep -Milliseconds 100 }
    $state = Invoke-NightWindow -RequestedMode 'Resume' -Path $planPath
    Assert-CudaProbe ($state.phase -eq 'resumed') 'Independent CUDA probe did not resume at the boundary.'
    $restored = $true
    $afterRows = @(Wait-CudaProbeRows $recordsPath ($pausedRows.Count + 3) 20)
    $afterIdentity = Get-NightProcessIdentity ([int]$worker.Id)
    Assert-CudaProbe ($afterIdentity.pid -eq $identity.pid -and $afterIdentity.start_time_utc_ticks -eq $identity.start_time_utc_ticks) 'Probe PID/creation identity changed across pause.'
    foreach ($row in $afterRows) {
        Assert-CudaProbe ([int]$row.pid -eq [int]$worker.Id -and [bool]$row.finite -and
            [double]$row.observed -eq [double]$row.expected -and [string]$row.device -like 'cuda*') 'CUDA probe contains invalid numerical/identity evidence.'
    }
    $idempotentResume = Invoke-NightWindow -RequestedMode 'Resume' -Path $planPath
    Assert-CudaProbe ($idempotentResume.phase -eq 'resumed') 'Repeated resume is not idempotent.'
    [IO.File]::WriteAllText($stopPath, 'independent CUDA engineering probe completed', $utf8)
    Assert-CudaProbe ($worker.WaitForExit(10000)) 'Probe did not exit after its normal stop request.'
    $worker.Refresh()
    Assert-CudaProbe ($worker.ExitCode -eq 0) 'Independent CUDA probe exited with a nonzero status.'
    $proof.status = 'PASS'
    $proof.pid = [int]$identity.pid
    $proof.controlled_probe_process_count = $processRecords.Count
    $proof.start_time_utc_ticks = [long]$identity.start_time_utc_ticks
    $proof.pause_at = $rawPlan.pause_at; $proof.resume_at = $rawPlan.resume_at
    $proof.paused_records = $pausedRows.Count; $proof.post_resume_records = $afterRows.Count
    $proof.paused_record_sha256 = $pausedHash.ToLowerInvariant()
    $proof.cpu_ticks_equal_during_pause = $true
    $proof.records_unchanged_during_pause = $true
    $proof.early_resume_rejected = $earlyResumeRejected
    $proof.original_pid_and_creation_resumed = $true
    $proof.cuda_arithmetic_after_resume = 'PASS'
    $proof.pause_and_resume_idempotent = $true
    $proof.worker_exit_code = $worker.ExitCode
} catch {
    $proof.status = 'FAIL'; $proof.error = $_.Exception.Message
    throw
} finally {
    # Only this test's identity is eligible for cleanup. Never inspect or act
    # on the real campaign. If necessary, first obey our short simulated gate.
    if ($null -ne $worker -and !$worker.HasExited) {
        if ($paused -and !$restored -and $null -ne $plan) {
            while ([DateTimeOffset]::UtcNow -lt $plan.resume_at) { Start-Sleep -Milliseconds 100 }
            try { $null = Invoke-NightWindow -RequestedMode 'Resume' -Path $planPath } catch {}
        }
        [IO.File]::WriteAllText($stopPath, 'independent probe cleanup', $utf8)
        if (!$worker.WaitForExit(10000)) {
            $current = Get-NightProcessIdentity ([int]$worker.Id)
            if ($null -ne $identity -and $current.start_time_utc_ticks -eq $identity.start_time_utc_ticks) {
                Stop-Process -Id ([int]$worker.Id) -ErrorAction Stop
            }
        }
    }
    $proof.completed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    [IO.File]::WriteAllText($proofPath, ($proof | ConvertTo-Json -Depth 10) + [Environment]::NewLine, $utf8)
}
$proof | ConvertTo-Json -Depth 10
