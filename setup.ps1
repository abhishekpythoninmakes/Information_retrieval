<#
.SYNOPSIS
    NeuralSearch IR System – Setup & Launch Script
.DESCRIPTION
    This script sets up the Python environment, installs dependencies, and launches the NeuralSearch application.
#>

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║        NeuralSearch - AI/ML Information Retrieval        ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# Check Python
if (-not (Get-Command "python" -ErrorAction SilentlyContinue)) {
    Write-Host "❌ Python not found. Please install Python 3.10+" -ForegroundColor Red
    exit 1
}

$pythonVersion = python --version 2>&1
Write-Host "✅ $pythonVersion detected" -ForegroundColor Green

# Create virtualenv if not exists
if (-not (Test-Path ".venv")) {
    Write-Host "📦 Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
}

# Activate virtual environment
Write-Host "🔌 Activating virtual environment..." -ForegroundColor Yellow
if (Test-Path ".venv\Scripts\Activate.ps1") {
    # Check execution policy first, try to set it for process scope if needed
    try {
        Set-ExecutionPolicy -ExecutionPolicy ReleaseSigned -Scope Process -Force -ErrorAction Stop
    } catch {
        Write-Host "⚠️  Could not set execution policy automatically. You may need to run: Set-ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Yellow
    }
    
    # Dot sourcing the activation script
    . .\.venv\Scripts\Activate.ps1
} else {
    Write-Host "❌ Virtual environment activation script not found!" -ForegroundColor Red
    exit 1
}

# Install dependencies
Write-Host "📥 Installing dependencies (this may take a minute for first run)..." -ForegroundColor Yellow
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

# Create data directory
if (-not (Test-Path "data")) {
    New-Item -ItemType Directory -Force -Path "data" | Out-Null
}

Write-Host ""
Write-Host "🚀 Starting NeuralSearch server..." -ForegroundColor Green
Write-Host "   First run will download the embedding model (~90MB)"
Write-Host "   and index the AI/ML corpus (~45 documents)"
Write-Host ""
Write-Host "   Open http://localhost:8000 in your browser"
Write-Host "   Press Ctrl+C to stop"
Write-Host ""

try {
    python main.py
} catch {
    Write-Host "❌ Application stopped with an error." -ForegroundColor Red
    Write-Host $_ -ForegroundColor Red
}
