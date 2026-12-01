param(
    [string]$Model = 'qwen2.5:0.5b-instruct',
    [switch]$Serial,
    [switch]$Tcg
)

$ErrorActionPreference = 'Stop'
if ($Model -ne 'qwen2.5:0.5b-instruct') {
    throw 'The bare-metal runtime currently targets qwen2.5:0.5b-instruct only.'
}

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$containerName = 'ai-os-qwen'
$modelPath = Join-Path $root 'models\qwen2.5-0.5b-instruct.gguf'
$modelDirectory = Split-Path -Parent $modelPath

if (-not (Test-Path -LiteralPath $modelPath)) {
    & (Join-Path $PSScriptRoot 'qwen-demo.ps1') -Model $Model -SetupOnly
    if ($LASTEXITCODE -ne 0) {
        throw 'Qwen Ollama setup failed.'
    }

    $modelFile = docker exec $containerName ollama show $Model --modelfile
    if ($LASTEXITCODE -ne 0) {
        throw "Could not locate the local Ollama model '$Model'."
    }
    $fromLine = $modelFile | Where-Object { $_ -match '^FROM\s+' } |
        Select-Object -First 1
    if (-not $fromLine -or $fromLine -notmatch '^FROM\s+(.+?)\s*$') {
        throw "Ollama did not report a model blob path for '$Model'."
    }

    New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
    $containerModelPath = $Matches[1]
    docker cp "${containerName}:$containerModelPath" $modelPath
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $modelPath)) {
        throw 'Failed to copy the local Qwen GGUF model into models\.'
    }
}

$toolchain = docker image inspect ai-os-lab:toolchain 2>$null
if ($LASTEXITCODE -ne 0) {
    throw 'Toolchain image is missing. Run .\scripts\build.ps1 first.'
}

$prepare = 'set -e; make qwen-iso QWEN_MODEL=models/qwen2.5-0.5b-instruct.gguf'
docker run --rm --user 1000:1000 -e HOME=/tmp `
    --mount "type=bind,source=$root,target=/work" `
    --workdir /work ai-os-lab:toolchain sh -c $prepare
if ($LASTEXITCODE -ne 0) {
    throw 'Qwen kernel ISO build failed.'
}

$hostQemu = Get-Command qemu-system-x86_64 -ErrorAction SilentlyContinue
if ($null -eq $hostQemu) {
    $installedQemu = 'C:\Program Files\qemu\qemu-system-x86_64.exe'
    if (Test-Path -LiteralPath $installedQemu) {
        $hostQemu = $installedQemu
    }
}

if ($null -eq $hostQemu) {
    if (-not $Serial) {
        throw 'QEMU is not installed on Windows. Use -Serial for the container serial fallback.'
    }
    docker run --rm -it --user 1000:1000 -e HOME=/tmp `
        --mount "type=bind,source=$root,target=/work" `
        --workdir /work ai-os-lab:toolchain `
        qemu-system-x86_64 -m 768M -cdrom build/ai-os-qwen.iso `
        -display none -vga none -no-reboot -serial stdio `
        -device isa-debug-exit,iobase=0xf4,iosize=0x04
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 1) {
        if ($Tcg) {
            throw 'Qwen AI OS QEMU run failed.'
        }
        throw 'Qwen AI OS QEMU run failed. If WHPX is unavailable, retry with -Tcg.'
    }
    return
}

$qemuPath = if ($hostQemu -is [string]) { $hostQemu } else { $hostQemu.Source }
$display = if ($Serial) { 'none' } else { 'gtk' }
$vga = if ($Serial) { 'none' } else { 'std' }
$acceleration = if ($Tcg) { 'tcg' } else { 'whpx' }
Write-Host 'Starting the bare-metal Qwen AI OS. Enter a prompt in the QEMU window or serial console.'
& $qemuPath -accel $acceleration -m 768M `
    -cdrom (Join-Path $root 'build\ai-os-qwen.iso') `
    -display $display -vga $vga -serial stdio `
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 -no-reboot
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 1) {
    throw 'Qwen AI OS QEMU run failed.'
}
