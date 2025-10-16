#!/usr/bin/env python3
"""
GPU Memory Monitoring Utility for TinyRecursiveModels
"""

import torch
import psutil
import time
from typing import Dict, Optional

class GPUMonitor:
    """Monitor GPU memory usage and log to W&B"""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.initial_memory = None
        self.peak_memory = 0
        
    def get_gpu_memory_info(self) -> Dict[str, float]:
        """Get current GPU memory information"""
        if not torch.cuda.is_available():
            return {"gpu_memory_used_mb": 0, "gpu_memory_total_mb": 0, "gpu_memory_percent": 0}
        
        # Get GPU memory info
        memory_allocated = torch.cuda.memory_allocated(self.device_id) / 1024**2  # MB
        memory_reserved = torch.cuda.memory_reserved(self.device_id) / 1024**2   # MB
        memory_total = torch.cuda.get_device_properties(self.device_id).total_memory / 1024**2  # MB
        
        # Track peak memory
        if memory_allocated > self.peak_memory:
            self.peak_memory = memory_allocated
            
        # Initialize baseline
        if self.initial_memory is None:
            self.initial_memory = memory_allocated
            
        return {
            "gpu_memory_used_mb": memory_allocated,
            "gpu_memory_reserved_mb": memory_reserved,
            "gpu_memory_total_mb": memory_total,
            "gpu_memory_percent": (memory_allocated / memory_total) * 100,
            "gpu_memory_peak_mb": self.peak_memory,
            "gpu_memory_delta_mb": memory_allocated - self.initial_memory,
            "gpu_memory_free_mb": memory_total - memory_allocated,
            "gpu_memory_available_mb": memory_total - memory_reserved
        }
    
    def get_system_memory_info(self) -> Dict[str, float]:
        """Get system memory information"""
        memory = psutil.virtual_memory()
        return {
            "system_memory_used_gb": memory.used / 1024**3,
            "system_memory_total_gb": memory.total / 1024**3,
            "system_memory_percent": memory.percent
        }
    
    def get_gpu_utilization(self) -> Dict[str, float]:
        """Get GPU utilization (if available)"""
        try:
            # This requires nvidia-ml-py or similar
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
            
            # Get utilization
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to watts
            
            return {
                "gpu_utilization_percent": util.gpu,
                "gpu_memory_utilization_percent": util.memory,
                "gpu_temperature_c": temp,
                "gpu_power_watts": power
            }
        except ImportError:
            return {
                "gpu_utilization_percent": 0,
                "gpu_memory_utilization_percent": 0,
                "gpu_temperature_c": 0,
                "gpu_power_watts": 0
            }
        except Exception:
            return {
                "gpu_utilization_percent": 0,
                "gpu_memory_utilization_percent": 0,
                "gpu_temperature_c": 0,
                "gpu_power_watts": 0
            }
    
    def get_all_metrics(self) -> Dict[str, float]:
        """Get all monitoring metrics"""
        metrics = {}
        metrics.update(self.get_gpu_memory_info())
        metrics.update(self.get_system_memory_info())
        metrics.update(self.get_gpu_utilization())
        return metrics
    
    def log_to_wandb(self, step: int, prefix: str = "monitoring"):
        """Log metrics to W&B"""
        try:
            import wandb
            metrics = self.get_all_metrics()
            wandb_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
            wandb.log(wandb_metrics, step=step)
        except ImportError:
            pass  # W&B not available
    
    def print_status(self):
        """Print current GPU status"""
        gpu_info = self.get_gpu_memory_info()
        sys_info = self.get_system_memory_info()
        
        print(f"🖥️  GPU Memory: {gpu_info['gpu_memory_used_mb']:.1f}MB / {gpu_info['gpu_memory_total_mb']:.1f}MB ({gpu_info['gpu_memory_percent']:.1f}%)")
        print(f"💾 System Memory: {sys_info['system_memory_used_gb']:.1f}GB / {sys_info['system_memory_total_gb']:.1f}GB ({sys_info['system_memory_percent']:.1f}%)")
        if gpu_info['gpu_memory_peak_mb'] > 0:
            print(f"📈 Peak GPU Memory: {gpu_info['gpu_memory_peak_mb']:.1f}MB")

# Global monitor instance
gpu_monitor = GPUMonitor()

def log_gpu_metrics(step: int, prefix: str = "monitoring"):
    """Convenience function to log GPU metrics"""
    gpu_monitor.log_to_wandb(step, prefix)

def print_gpu_status():
    """Convenience function to print GPU status"""
    gpu_monitor.print_status()

if __name__ == "__main__":
    # Test the monitor
    print("🧪 Testing GPU Monitor...")
    monitor = GPUMonitor()
    metrics = monitor.get_all_metrics()
    
    print("\n📊 Current Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.2f}")
    
    print("\n🖥️  GPU Status:")
    monitor.print_status()

