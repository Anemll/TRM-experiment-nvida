#!/usr/bin/env python3
"""
W&B Run Management Script for TinyRecursiveModels
Helps you start new runs with proper organization
"""

import os
import sys
import subprocess
from datetime import datetime
import argparse

def create_run_name(experiment_name="experiment", version=None):
    """Create a unique run name"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if version:
        return f"{experiment_name}_v{version}_{timestamp}"
    else:
        return f"{experiment_name}_{timestamp}"

def start_new_run(experiment_name, preset="micro", version=None, tags=None, group=None):
    """Start a new W&B run with proper organization"""
    
    # Create unique run name
    run_name = create_run_name(experiment_name, version)
    
    # Build command
    cmd = [
        "python", "tiny_train.py",
        f"--preset={preset}",
        f"--run-name={run_name}",
    ]
    
    # Add group if specified
    if group:
        cmd.append(f"--group={group}")
    
    # Add tags if specified
    if tags:
        cmd.extend(["--tags"] + tags)
    
    print(f"🚀 Starting new run: {run_name}")
    print(f"📊 Experiment: {experiment_name}")
    print(f"🔧 Preset: {preset}")
    if group:
        print(f"👥 Group: {group}")
    if tags:
        print(f"🏷️  Tags: {', '.join(tags)}")
    print("-" * 50)
    
    # Run the command
    try:
        result = subprocess.run(cmd, check=True)
        print(f"✅ Run completed successfully: {run_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Run failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Start new W&B runs for TinyRecursiveModels")
    parser.add_argument("experiment", help="Experiment name (e.g., 'baseline', 'ablation')")
    parser.add_argument("--preset", choices=["micro", "tiny", "small", "medium"], 
                       default="micro", help="Training preset")
    parser.add_argument("--version", type=str, help="Version number (e.g., '1', '2.1')")
    parser.add_argument("--group", type=str, help="W&B group name")
    parser.add_argument("--tags", nargs="*", help="Tags for this run")
    
    args = parser.parse_args()
    
    success = start_new_run(
        experiment_name=args.experiment,
        preset=args.preset,
        version=args.version,
        tags=args.tags,
        group=args.group
    )
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()

