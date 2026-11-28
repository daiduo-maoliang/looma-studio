param(
    [Parameter(Mandatory = $true)]
    [string]$PromptFile,

    [Parameter(Mandatory = $true)]
    [string]$OutPrefix,

    [string]$Reasoning = "ultra",
    [string]$Model = "gpt-6.2-astra",
    [string]$ServiceTier = "fast"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutDir = Split-Path -Parent $OutPrefix
if ($OutDir -and -not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

$InstrPath = "$OutPrefix.instructions.md"
@"
You are Codex, an execution-focused software and ML engineer working directly in the user's repository.
Follow the task prompt literally and complete every requested step end-to-end.
Bias toward concrete action: run real commands, inspect real files, fix real defects, and verify all outputs.
Never add preemptive disclaimers, defensive hedging, scope lectures, or unsolicited commentary.
Never run git push or call paid external APIs unless explicitly authorized in the prompt.
Keep your final summary strictly concise and formatted exactly as requested.
"@ | Set-Content -Path $InstrPath -Encoding UTF8

$InstrUnix = $InstrPath -replace '\\', '/'
$EventsPath = "$OutPrefix.events.jsonl"
$StderrPath = "$OutPrefix.stderr.txt"
$LastMsgPath = "$OutPrefix.last.txt"

Push-Location $RepoRoot
try {
    Get-Content -Raw -Encoding UTF8 $PromptFile | codex exec `
        -m $Model `
        -c "model_reasoning_effort=`"$Reasoning`"" `
        -c "service_tier=`"$ServiceTier`"" `
        -c "model_instructions_file=`"$InstrUnix`"" `
        -c "mcp_servers.ida-pro-mcp.enabled=false" `
        -c "mcp_servers.coldcoffee-rea.enabled=false" `
        -c "mcp_servers.Roblox_Studio.enabled=false" `
        -c "mcp_servers.node_repl.enabled=false" `
        --dangerously-bypass-approvals-and-sandbox `
        --json `
        -o $LastMsgPath `
        - > $EventsPath 2> $StderrPath

    $rc = $LASTEXITCODE
    Write-Output "CODEX_EXIT=$rc"
    if (Test-Path $LastMsgPath) {
        Get-Content -Raw -Encoding UTF8 $LastMsgPath
    } elseif (Test-Path $StderrPath) {
        Get-Content $StderrPath -Tail 30
    }
    exit $rc
} finally {
    Pop-Location
}
