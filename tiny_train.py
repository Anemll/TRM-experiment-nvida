#!/usr/bin/env python3
"""
Tiny Training Script for TinyRecursiveModels
Simplified script for quick testing with small parameters
"""

import os
import sys
import subprocess
import time
from datetime import datetime
from gpu_monitor import print_gpu_status, log_gpu_metrics

def run_tiny_training(
    data_path="data/arc1concept-aug-1000",
    hidden_size=128,
    num_heads=2,
    batch_size=32,
    epochs=1,
    run_name=None,
    use_wandb=True,
    gpu_count=1,
    use_torchrun=False,
    run_group=None,
    tags=None
):
    """
    Run tiny training with simplified parameters
    
    Args:
        data_path: Path to dataset
        hidden_size: Model hidden dimension (default: 128)
        num_heads: Number of attention heads (default: 2)
        batch_size: Batch size (default: 32)
        epochs: Number of epochs (default: 1)
        run_name: Name for this run (auto-generated if None)
        use_wandb: Whether to use Weights & Biases logging
        gpu_count: Number of GPUs to use (default: 1)
    """
    
    # Generate run name if not provided
    if run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"tiny_test_{timestamp}"
    
    print(f"🚀 Starting Tiny Training")
    print(f"📊 Run Name: {run_name}")
    print(f"🧠 Hidden Size: {hidden_size}")
    print(f"👥 Attention Heads: {num_heads}")
    print(f"📦 Batch Size: {batch_size}")
    print(f"🔄 Epochs: {epochs}")
    print(f"📈 W&B Logging: {'Yes' if use_wandb else 'No'}")
    print(f"🎮 GPUs: {gpu_count}")
    print("-" * 50)
    
    # Show initial GPU status
    print("🖥️  Initial GPU Status:")
    print_gpu_status()
    print("-" * 50)
    
    # Check if data exists
    if not os.path.exists(data_path):
        print(f"❌ Error: Data path '{data_path}' not found!")
        print(f"💡 Make sure you've prepared the dataset first.")
        return False
    
    # Check W&B login if using it
    if use_wandb:
        try:
            result = subprocess.run(["wandb", "status"], capture_output=True, text=True)
            if result.returncode != 0:
                print("⚠️  W&B not logged in. Run 'wandb login' first or set use_wandb=False")
                return False
        except FileNotFoundError:
            print("⚠️  W&B not installed. Install with 'pip install wandb' or set use_wandb=False")
            return False
    
    # Build command - use direct python by default to avoid distributed issues
    if use_torchrun and gpu_count > 1:
        cmd = [
            "torchrun",
            f"--nproc-per-node={gpu_count}",
            "--rdzv_backend=c10d",
            "--rdzv_endpoint=localhost:0",
            "--nnodes=1",
            "pretrain.py",
        ]
    else:
        cmd = [
            "python",
            "pretrain.py",
        ]
    
    # Add common arguments
    cmd.extend([
        "arch=trm",
        f'data_paths=["{data_path}"]',
        "arch.L_layers=2",
        "arch.H_cycles=3",
        "arch.L_cycles=4",
        f"arch.hidden_size={hidden_size}",
        f"arch.num_heads={num_heads}",
        f"global_batch_size={batch_size}",
        f"epochs={epochs}",
        "eval_interval=50",
        f"+run_name={run_name}",
        "ema=True",
        'evaluators=[]'
    ])
    
    # Prepare environment for subprocess
    env = os.environ.copy()
    if run_group:
        env["WANDB_RUN_GROUP"] = run_group
    if tags:
        env["WANDB_TAGS"] = ",".join(tags)
    
    # Disable W&B if requested
    if not use_wandb:
        cmd.extend(["wandb.mode=disabled"])
    
    print(f"🔧 Command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Run training
    start_time = time.time()
    try:
        result = subprocess.run(cmd, check=True, env=env)
        end_time = time.time()
        duration = end_time - start_time
        
        print("✅ Training completed successfully!")
        print(f"⏱️  Duration: {duration:.1f} seconds")
        
        if use_wandb:
            print(f"📊 View results at: https://wandb.ai/")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with error code: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    """Main function with command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Tiny Training Script for TinyRecursiveModels")
    parser.add_argument("--data-path", default="data/arc1concept-aug-1000", 
                       help="Path to dataset (default: data/arc1concept-aug-1000)")
    parser.add_argument("--hidden-size", type=int, default=128,
                       help="Model hidden dimension (default: 128)")
    parser.add_argument("--num-heads", type=int, default=2,
                       help="Number of attention heads (default: 2)")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size (default: 32)")
    parser.add_argument("--epochs", type=int, default=1,
                       help="Number of epochs (default: 1)")
    parser.add_argument("--run-name", type=str, default=None,
                       help="Name for this run (auto-generated if not provided)")
    parser.add_argument("--no-wandb", action="store_true",
                       help="Disable Weights & Biases logging")
    parser.add_argument("--gpus", type=int, default=1,
                       help="Number of GPUs to use (default: 1)")
    parser.add_argument("--torchrun", action="store_true",
                       help="Use torchrun for distributed training (default: False, uses direct python)")
    parser.add_argument("--group", type=str, default=None,
                       help="W&B run group name to organize related runs")
    parser.add_argument("--tags", type=str, nargs="*", default=[],
                       help="W&B tags for this run (e.g., --tags experiment micro-test)")
    
    # Preset configurations
    parser.add_argument("--preset", choices=["micro", "tiny", "small", "medium"], 
                       help="Use preset configurations")
    
    args = parser.parse_args()
    
    # Apply presets
    if args.preset == "micro":
        args.hidden_size = 128
        args.num_heads = 1
        args.batch_size = 16
        args.epochs = 1
        print("🔬 Using MICRO preset (fastest)")
    elif args.preset == "tiny":
        args.hidden_size = 128
        args.num_heads = 2
        args.batch_size = 16
        args.epochs = 1
        print("🧪 Using TINY preset (default)")
    elif args.preset == "small":
        args.hidden_size = 256
        args.num_heads = 4
        args.batch_size = 64
        args.epochs = 2
        print("🔬 Using SMALL preset")
    elif args.preset == "medium":
        args.hidden_size = 512
        args.num_heads = 8
        args.batch_size = 32
        args.epochs = 100
        print("🔬 Using MEDIUM preset")
    
    # Run training
    success = run_tiny_training(
        data_path=args.data_path,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        batch_size=args.batch_size,
        epochs=args.epochs,
        run_name=args.run_name,
        use_wandb=not args.no_wandb,
        gpu_count=args.gpus,
        use_torchrun=args.torchrun,
        run_group=args.group,
        tags=args.tags
    )
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
