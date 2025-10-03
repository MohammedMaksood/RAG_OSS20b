#!/bin/bash

# Islamic RAG System - Quick Setup Script

set -e

echo "======================================"
echo "Islamic RAG System - Quick Setup"
echo "======================================"
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo "✓ Pip upgraded"

# Install dependencies
echo ""
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt > /dev/null 2>&1
echo "✓ Dependencies installed"

# Create .env if it doesn't exist
if [ ! -f ".env" ]; then
    echo ""
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "✓ .env file created"
    echo ""
    echo "⚠️  IMPORTANT: Please edit .env with your credentials:"
    echo "   - QDRANT_URL"
    echo "   - QDRANT_API_KEY"
    echo "   - LANGSMITH_API_KEY (optional)"
else
    echo "✓ .env file already exists"
fi

# Create logs directory
mkdir -p logs
echo "✓ Logs directory created"

# Check Ollama
echo ""
echo "Checking Ollama installation..."
if command -v ollama &> /dev/null; then
    echo "✓ Ollama is installed"

    # Check if gpt-oss:20b model is available
    if ollama list | grep -q "gpt-oss:20b"; then
        echo "✓ gpt-oss:20b model is available"
    else
        echo ""
        echo "⚠️  gpt-oss:20b model not found"
        echo "   Run: ollama pull gpt-oss:20b"
    fi
else
    echo "⚠️  Ollama is not installed"
    echo "   Install from: https://ollama.ai"
fi

echo ""
echo "======================================"
echo "Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Configure your .env file:"
echo "   nano .env"
echo ""
echo "2. If Ollama is not installed:"
echo "   Visit https://ollama.ai and install it"
echo "   Then run: ollama pull gpt-oss:20b"
echo ""
echo "3. Ingest your PDF documents:"
echo "   python scripts/ingest_pdfs.py data/pdfs"
echo ""
echo "4. Launch the Streamlit UI:"
echo "   streamlit run ui/streamlit_app.py"
echo ""
echo "5. Or run the FastAPI server:"
echo "   python src/api/main.py"
echo ""
echo "======================================"
echo ""
