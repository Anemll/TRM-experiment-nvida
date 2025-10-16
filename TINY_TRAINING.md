# Tiny Training Script

A simplified training script for quick testing of TinyRecursiveModels with small parameters.

## Quick Start

### 1. Run the setup script
```bash
cd /home/sb/GITHUB/TinyRecursiveModels
./quick_test.sh
```

### 2. Or run directly with presets

**Micro test (fastest - 64 dim, 1 head):**
```bash
python tiny_train.py --preset micro
```

**Tiny test (default - 128 dim, 2 heads):**
```bash
python tiny_train.py --preset tiny
```

**Small test (256 dim, 4 heads):**
```bash
python tiny_train.py --preset small
```

## Custom Configuration

```bash
# Custom parameters
python tiny_train.py \
    --hidden-size 64 \
    --num-heads 1 \
    --batch-size 16 \
    --epochs 1 \
    --run-name "my_test"

# Without W&B logging
python tiny_train.py --preset micro --no-wandb

# With multiple GPUs
python tiny_train.py --preset tiny --gpus 2
```

## Preset Configurations

| Preset | Hidden Size | Heads | Batch Size | Epochs | Expected Time |
|--------|-------------|-------|------------|--------|---------------|
| micro  | 64          | 1     | 16         | 1      | ~30 seconds   |
| tiny   | 128         | 2     | 32         | 1      | ~1 minute     |
| small  | 256         | 4     | 64         | 2      | ~3 minutes    |
| medium | 512         | 8     | 128        | 5      | ~10 minutes   |

## Monitoring Progress

### Console Output
The script provides real-time progress updates:
```
🚀 Starting Tiny Training
📊 Run Name: tiny_test_20241201_143022
🧠 Hidden Size: 128
👥 Attention Heads: 2
📦 Batch Size: 32
🔄 Epochs: 1
📈 W&B Logging: Yes
🎮 GPUs: 1
```

### Weights & Biases
If W&B is enabled, view results at: https://wandb.ai/

### Check Training Status
```bash
# Check if training is running
ps aux | grep pretrain.py

# Check GPU usage
nvidia-smi

# Check system resources
htop
```

## Troubleshooting

### Common Issues

1. **Dataset not found:**
   ```bash
   # Build the dataset first
   python -m dataset.build_arc_dataset \
       --input-file-prefix kaggle/combined/arc-agi \
       --output-dir data/arc1concept-aug-1000 \
       --subsets training evaluation concept \
       --test-set-name evaluation
   ```

2. **W&B not logged in:**
   ```bash
   wandb login
   # Or run without W&B
   python tiny_train.py --preset micro --no-wandb
   ```

3. **CUDA out of memory:**
   ```bash
   # Use smaller parameters
   python tiny_train.py --preset micro
   ```

4. **Permission denied:**
   ```bash
   chmod +x tiny_train.py
   chmod +x quick_test.sh
   ```

## Command Line Options

```bash
python tiny_train.py --help
```

**Available options:**
- `--data-path`: Path to dataset
- `--hidden-size`: Model hidden dimension
- `--num-heads`: Number of attention heads
- `--batch-size`: Batch size
- `--epochs`: Number of epochs
- `--run-name`: Name for this run
- `--no-wandb`: Disable W&B logging
- `--gpus`: Number of GPUs to use
- `--preset`: Use preset configuration (micro/tiny/small/medium)

## Expected Output

Successful training will show:
```
✅ Training completed successfully!
⏱️  Duration: 45.2 seconds
📊 View results at: https://wandb.ai/
```

Failed training will show:
```
❌ Training failed with error code: 1
```

## Next Steps

After successful testing, you can:
1. Increase parameters for longer training
2. Use the full training script for production runs
3. Experiment with different architectures
4. Analyze results in W&B dashboard

