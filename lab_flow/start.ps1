$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$root = (Get-Location).Path
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $root
$env:LANGFLOW_CONFIG_DIR = "$root\.runtime\langflow-data"
$env:LANGFLOW_LOAD_FLOWS_PATH = "$root\lab_flow\flows"
$env:LANGFLOW_DO_NOT_TRACK = 'true'
if (Test-Path "$HOME\.cache\huggingface\hub\models--intfloat--multilingual-e5-small\refs\main") { $env:HF_HUB_OFFLINE = "1" }
$env:LANGFLOW_AUTO_LOGIN = 'true'
$python = "$root\.runtime\flow\Scripts\python.exe"
New-Item -ItemType Directory -Force $env:LANGFLOW_CONFIG_DIR | Out-Null

function Start-LabService($exe, $arguments, $port, $label) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        Write-Host "Port $port already in use, skipping $label"
        return
    }
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput ".runtime\$label.out.log" -RedirectStandardError ".runtime\$label.err.log"
    $process.Id | Set-Content ".runtime\$label.pid"
}

Start-LabService '.runtime\llama-b11429\llama-server.exe' '-m models/qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen --port 8792 --host 127.0.0.1 -c 8192 -np 2 -t 6' 8792 'qwen'
Start-LabService $python '-m lab_flow.server' 8791 'fastmcp'
Start-LabService $python '-m langflow run --host 127.0.0.1 --port 7860' 7860 'langflow'

