param([string]$ProjectDirectory = (Join-Path $PSScriptRoot 'hw'))
$ErrorActionPreference = 'Stop'
$root = Join-Path $ProjectDirectory 'prefill_hw.runs'
$vivado = if ($env:VIVADO) { $env:VIVADO } else { 'vivado' }
$parts = @('projection', 'ps7', 'reset0', 'control_bus', 'weight_bus', 'activations_bus', 'performance')
function Invoke-Build($folder, $script, $threads, $checkpoint) {
    Push-Location "$root/$folder"
    try {
        if (Test-Path $checkpoint) { return }
        @("set_param general.maxThreads $threads", 'set_param synth.enableParallelHelperSpawn none', "source $script") | Set-Content -Encoding ascii run_system.tcl
        Write-Output "RUN $folder"
        & $vivado -mode batch -notrace -source run_system.tcl -log run_system.log -journal run_system.jou
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $checkpoint)) { throw "$folder failed ($LASTEXITCODE)" }
        Write-Output "DONE $folder"
    } finally { Pop-Location }
}
foreach ($p in $parts) {
    $ip = "prefill_bd_${p}_0"
    Invoke-Build "${ip}_synth_1" "$ip.tcl" 2 "$ip.dcp"
}
Invoke-Build 'synth_1' 'prefill_bd_wrapper.tcl' 2 'prefill_bd_wrapper.dcp'
Invoke-Build 'impl_1' 'prefill_bd_wrapper.tcl' 4 'prefill_bd_wrapper.bit'

