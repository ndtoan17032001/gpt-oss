# Script to run Ollama and test GPT-OSS model

# Add Ollama to PATH
$env:Path += ";C:\Users\$env:USERNAME\AppData\Local\Programs\Ollama"

# Check Ollama version
Write-Host "Checking Ollama version..." -ForegroundColor Green
ollama --version

# Pull GPT-OSS 20B model
Write-Host "`nPulling gpt-oss:20b model..." -ForegroundColor Green
ollama pull gpt-oss:20b

# Test the model
Write-Host "`nTesting model with a simple prompt..." -ForegroundColor Green
Write-Host "You can now use: ollama run gpt-oss:20b" -ForegroundColor Yellow
