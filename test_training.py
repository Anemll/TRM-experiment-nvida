#!/usr/bin/env python3
"""
Test training script that bypasses adam_atan2 issues
"""

import os
import sys
import subprocess

def run_simple_test():
    """Run a simple test without the problematic optimizer"""
    print("🧪 Running simple training test...")
    
    # Set environment to disable adam_atan2
    env = os.environ.copy()
    env['PYTHONPATH'] = '/home/sb/GITHUB/TinyRecursiveModels'
    
    # Try running with a simple configuration
    cmd = [
        "python", "pretrain.py",
        "arch=trm",
        'data_paths=["data/arc1concept-aug-1000"]',
        "arch.L_layers=1",
        "arch.H_cycles=1", 
        "arch.L_cycles=1",
        "arch.hidden_size=32",
        "arch.num_heads=1",
        "global_batch_size=8",
        "epochs=1",
        "eval_interval=1",
        "+run_name=simple_test",
        "ema=False"
    ]
    
    print(f"🔧 Command: {' '.join(cmd)}")
    print("-" * 50)
    
    try:
        result = subprocess.run(cmd, env=env, timeout=300)  # 5 minute timeout
        if result.returncode == 0:
            print("✅ Simple test completed successfully!")
            return True
        else:
            print(f"❌ Simple test failed with code: {result.returncode}")
            return False
    except subprocess.TimeoutExpired:
        print("⏰ Test timed out after 5 minutes")
        return False
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False

if __name__ == "__main__":
    success = run_simple_test()
    sys.exit(0 if success else 1)
