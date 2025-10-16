#!/bin/bash
# Quick Test Script for TinyRecursiveModels

set -e  # Exit on any error

echo "🚀 TinyRecursiveModels Quick Test Setup"
echo "========================================"

# Check if we're in the right directory
if [ ! -f "pretrain.py" ]; then
    echo "❌ Error: Not in TinyRecursiveModels directory"
    echo "💡 Please run: cd /home/sb/GITHUB/TinyRecursiveModels"
    exit 1
fi

# Check Python environment
echo "🐍 Checking Python environment..."
python --version

# Check if required packages are installed
echo "📦 Checking dependencies..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import wandb; print(f'W&B: {wandb.__version__}')" 2>/dev/null || echo "⚠️  W&B not installed"

# Check if data exists
if [ ! -d "data/arc1concept-aug-1000" ]; then
    echo "📊 Dataset not found. Building dataset..."
    echo "💡 This may take a few minutes..."
    python -m dataset.build_arc_dataset \
        --input-file-prefix kaggle/combined/arc-agi \
        --output-dir data/arc1concept-aug-1000 \
        --subsets training evaluation concept \
        --test-set-name evaluation
else
    echo "✅ Dataset found: data/arc1concept-aug-1000"
fi

# Make the script executable
chmod +x tiny_train.py

echo ""
echo "🎯 Ready to run tests! Choose an option:"
echo ""
echo "1. Micro test (fastest, 64 dim, 1 head):"
echo "   python tiny_train.py --preset micro"
echo ""
echo "2. Tiny test (default, 128 dim, 2 heads):"
echo "   python tiny_train.py --preset tiny"
echo ""
echo "3. Custom test:"
echo "   python tiny_train.py --hidden-size 64 --batch-size 16 --epochs 1"
echo ""
echo "4. Without W&B logging:"
echo "   python tiny_train.py --preset micro --no-wandb"
echo ""
echo "5. Check W&B login:"
echo "   wandb status"
echo ""

# Ask if user wants to run a test now
read -p "🤔 Run a micro test now? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🏃 Running micro test..."
    python tiny_train.py --preset micro --no-wandb
fi

echo "✅ Setup complete!"

