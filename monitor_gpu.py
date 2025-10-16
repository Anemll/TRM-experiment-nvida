#!/usr/bin/env python3
"""
Real-time GPU monitoring script for TinyRecursiveModels
"""

import time
import subprocess
import sys
from gpu_monitor import GPUMonitor

def monitor_gpu_continuous(interval: int = 5):
    """Monitor GPU continuously"""
    monitor = GPUMonitor()
    
    print("🖥️  Starting GPU Monitoring...")
    print("Press Ctrl+C to stop")
    print("-" * 60)
    
    try:
        while True:
            # Clear screen (optional)
            # os.system('clear' if os.name == 'posix' else 'cls')
            
            print(f"\n⏰ {time.strftime('%H:%M:%S')} - GPU Status:")
            monitor.print_status()
            
            # Also show nvidia-smi output
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], 
                                      capture_output=True, text=True, timeout=2)
                if result.returncode == 0:
                    gpu, mem_used, mem_total, temp = result.stdout.strip().split(', ')
                    print(f"📊 nvidia-smi: GPU {gpu}%, Memory {mem_used}MB/{mem_total}MB, Temp {temp}°C")
            except:
                pass
            
            print("-" * 60)
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")

def monitor_training_process():
    """Monitor GPU while training is running"""
    monitor = GPUMonitor()
    
    print("🔍 Looking for training processes...")
    
    # Check for training processes
    try:
        result = subprocess.run(['pgrep', '-f', 'pretrain.py'], capture_output=True, text=True)
        if result.returncode == 0:
            pids = result.stdout.strip().split('\n')
            print(f"📋 Found training processes: {', '.join(pids)}")
        else:
            print("❌ No training processes found")
            return
    except:
        print("❌ Could not check for training processes")
        return
    
    print("🖥️  Monitoring GPU during training...")
    print("Press Ctrl+C to stop")
    print("-" * 60)
    
    try:
        while True:
            print(f"\n⏰ {time.strftime('%H:%M:%S')} - Training GPU Status:")
            monitor.print_status()
            
            # Check if training is still running
            try:
                result = subprocess.run(['pgrep', '-f', 'pretrain.py'], capture_output=True, text=True)
                if result.returncode != 0:
                    print("✅ Training completed!")
                    break
            except:
                pass
            
            print("-" * 60)
            time.sleep(10)  # Check every 10 seconds
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GPU Monitoring for TinyRecursiveModels")
    parser.add_argument("--interval", type=int, default=5, help="Monitoring interval in seconds")
    parser.add_argument("--training", action="store_true", help="Monitor during training")
    
    args = parser.parse_args()
    
    if args.training:
        monitor_training_process()
    else:
        monitor_gpu_continuous(args.interval)

