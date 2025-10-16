#!/usr/bin/env python3
"""
Real-time GPU Memory Monitoring for TinyRecursiveModels
Shows GPU memory usage in real-time during training
"""

import time
import subprocess
import sys
from gpu_monitor import GPUMonitor

def monitor_gpu_memory(interval=2):
    """Monitor GPU memory usage in real-time"""
    monitor = GPUMonitor()
    
    print("🖥️  GPU Memory Monitor - Press Ctrl+C to stop")
    print("=" * 60)
    
    try:
        while True:
            # Get current GPU memory info
            gpu_info = monitor.get_gpu_memory_info()
            
            # Clear screen and show header
            print("\033[2J\033[H", end="")  # Clear screen
            print("🖥️  GPU Memory Monitor - Real-time")
            print("=" * 60)
            print(f"⏰ {time.strftime('%H:%M:%S')}")
            print()
            
            # GPU Memory Status
            used_mb = gpu_info['gpu_memory_used_mb']
            total_mb = gpu_info['gpu_memory_total_mb']
            percent = gpu_info['gpu_memory_percent']
            peak_mb = gpu_info['gpu_memory_peak_mb']
            free_mb = gpu_info['gpu_memory_free_mb']
            
            print(f"📊 GPU Memory Status:")
            print(f"   Used:  {used_mb:8.1f} MB ({percent:5.1f}%)")
            print(f"   Free:  {free_mb:8.1f} MB")
            print(f"   Total: {total_mb:8.1f} MB")
            print(f"   Peak:  {peak_mb:8.1f} MB")
            print()
            
            # Memory bar visualization
            bar_length = 50
            filled_length = int(bar_length * percent / 100)
            bar = "█" * filled_length + "░" * (bar_length - filled_length)
            print(f"   [{bar}] {percent:.1f}%")
            print()
            
            # Check for training processes
            try:
                result = subprocess.run(['pgrep', '-f', 'pretrain.py'], capture_output=True, text=True)
                if result.returncode == 0:
                    pids = result.stdout.strip().split('\n')
                    print(f"🚀 Training active (PIDs: {', '.join(pids)})")
                else:
                    print("⏸️  No training processes detected")
            except:
                print("❓ Could not check training status")
            
            print()
            print("Press Ctrl+C to stop monitoring")
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")

def show_gpu_summary():
    """Show a one-time GPU memory summary"""
    monitor = GPUMonitor()
    gpu_info = monitor.get_gpu_memory_info()
    sys_info = monitor.get_system_memory_info()
    
    print("🖥️  GPU Memory Summary")
    print("=" * 40)
    print(f"GPU Memory Used:  {gpu_info['gpu_memory_used_mb']:.1f} MB")
    print(f"GPU Memory Total: {gpu_info['gpu_memory_total_mb']:.1f} MB")
    print(f"GPU Memory %:     {gpu_info['gpu_memory_percent']:.1f}%")
    print(f"Peak Memory:      {gpu_info['gpu_memory_peak_mb']:.1f} MB")
    print()
    print(f"System Memory:    {sys_info['system_memory_used_gb']:.1f} GB / {sys_info['system_memory_total_gb']:.1f} GB")
    print(f"System Memory %:  {sys_info['system_memory_percent']:.1f}%")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GPU Memory Monitor")
    parser.add_argument("--interval", type=int, default=2, help="Update interval in seconds")
    parser.add_argument("--summary", action="store_true", help="Show one-time summary")
    
    args = parser.parse_args()
    
    if args.summary:
        show_gpu_summary()
    else:
        monitor_gpu_memory(args.interval)
