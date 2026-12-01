param(
    [string]$Model = 'qwen2.5:0.5b-instruct',
    [string]$Prompt,
    [switch]$Interactive,
    [switch]$SetupOnly,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$containerName = 'ai-os-qwen'
$volumeName = 'ai-os-ollama-models'

if ($Stop) {
    $running = docker ps --filter "name=^/$containerName$" --format '{{.Names}}'
    if ($running -eq $containerName) {
        docker stop $containerName | Out-Null
        Write-Host "Stopped container '$containerName'. The model files remain in volume '$volumeName'."
    } else {
        Write-Host "Container '$containerName' is not running."
    }
    return
}

if (-not (docker image inspect ollama/ollama:latest 2>$null)) {
    Write-Host 'Pulling the Ollama runtime image (first run only)...'
    docker pull ollama/ollama:latest
    if ($LASTEXITCODE -ne 0) { throw 'Failed to pull ollama/ollama:latest.' }
}

$existing = docker ps --filter "name=^/$containerName$" --format '{{.Names}}'
if ($existing -eq $containerName) {
    Write-Host "Reusing running container '$containerName'."
} else {
    $stopped = docker ps -a --filter "name=^/$containerName$" --format '{{.Names}}'
    if ($stopped -eq $containerName) {
        docker start $containerName | Out-Null
    } else {
        Write-Host 'Starting the local Qwen runtime...'
        docker run -d --name $containerName `
            -p 11434:11434 `
            -v "${volumeName}:/root/.ollama" `
            ollama/ollama:latest serve | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { throw 'Failed to start the Ollama container.' }
}

# Wait for the HTTP endpoint to become ready.
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $ready) { throw 'Ollama did not become ready on http://127.0.0.1:11434.' }

$models = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 10
if ($models.models.name -notcontains $Model -and
    $models.models.model -notcontains $Model) {
    Write-Host "Downloading model '$Model' (first run only, roughly 400 MB)..."
    docker exec $containerName ollama pull $Model
    if ($LASTEXITCODE -ne 0) { throw "Failed to pull model '$Model'." }
}

Write-Host "Qwen is running entirely in local container '$containerName'."
if ($SetupOnly) {
    Write-Host 'Setup complete. Use .\scripts\qwen-demo.ps1 -Interactive to chat.'
    return
}
if (-not $PSBoundParameters.ContainsKey('Prompt') -and -not $Interactive) {
    $Prompt = 'Explain in 3 sentences what a unikernel is.'
    Write-Host "No prompt supplied; using the demo prompt: $Prompt"
    Write-Host 'Use -Interactive for a chat with history.'
}

if ($PSBoundParameters.ContainsKey('Prompt')) {
    $body = @{
        model = $Model
        prompt = $Prompt
        stream = $false
    } | ConvertTo-Json

    Write-Host "--- $Model ---"
    $response = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/generate' `
        -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 300
    Write-Host $response.response
}

if ($Interactive) {
    Write-Host ''
    Write-Host 'Interactive mode. Type /exit to quit.'
    $messages = @(
        @{
            role = 'system'
            content = 'You are a concise, helpful local demo assistant.'
        }
    )
    while ($true) {
        $input = Read-Host 'you'
        if ($input -eq '/exit') { break }
        if ([string]::IsNullOrWhiteSpace($input)) { continue }
        $messages += @{ role = 'user'; content = $input }
        $chatBody = @{
            model = $Model
            messages = $messages
            stream = $false
        } | ConvertTo-Json -Depth 5
        $chat = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/chat' `
            -Method Post -Body $chatBody -ContentType 'application/json' -TimeoutSec 300
        $messages += @{ role = 'assistant'; content = $chat.message.content }
        Write-Host "qwen: $($chat.message.content)"
    }
}

Write-Host 'The Qwen runtime remains running locally. Use .\scripts\qwen-demo.ps1 -Stop to stop it.'
