#!/usr/bin/env python3
"""
Simple test script to verify the environment works
"""

import sys
import os

def test_imports():
    """Test all critical imports"""
    print("🧪 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ CUDA device: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import wandb
        print(f"✅ W&B: {wandb.__version__}")
    except ImportError as e:
        print(f"❌ W&B import failed: {e}")
        return False
    
    try:
        import tqdm
        print(f"✅ tqdm: {tqdm.__version__}")
    except ImportError as e:
        print(f"❌ tqdm import failed: {e}")
        return False
    
    try:
        import hydra
        print(f"✅ Hydra: {hydra.__version__}")
    except ImportError as e:
        print(f"❌ Hydra import failed: {e}")
        return False
    
    # Test adam_atan2 (this will fail, but that's expected)
    try:
        import adam_atan2
        print("✅ adam_atan2: Available")
    except ImportError as e:
        print(f"⚠️  adam_atan2: {e} (This is the known issue)")
    
    return True

def test_data():
    """Test if data exists"""
    print("\n📊 Testing data...")
    
    data_path = "data/arc1concept-aug-1000"
    if os.path.exists(data_path):
        print(f"✅ Dataset found: {data_path}")
        return True
    else:
        print(f"❌ Dataset not found: {data_path}")
        return False

def test_simple_torch():
    """Test basic PyTorch functionality"""
    print("\n🔥 Testing PyTorch...")
    
    try:
        import torch
        
        # Test tensor creation
        x = torch.randn(2, 3)
        print(f"✅ Tensor creation: {x.shape}")
        
        # Test CUDA if available
        if torch.cuda.is_available():
            x_cuda = x.cuda()
            print(f"✅ CUDA tensor: {x_cuda.device}")
        else:
            print("⚠️  CUDA not available")
        
        return True
    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        return False

def main():
    print("🚀 TinyRecursiveModels Environment Test")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_imports()
    
    # Test data
    data_ok = test_data()
    
    # Test PyTorch
    torch_ok = test_simple_torch()
    
    print("\n" + "=" * 50)
    print("📋 Test Results:")
    print(f"  Imports: {'✅' if imports_ok else '❌'}")
    print(f"  Data: {'✅' if data_ok else '❌'}")
    print(f"  PyTorch: {'✅' if torch_ok else '❌'}")
    
    if imports_ok and data_ok and torch_ok:
        print("\n🎉 Environment is ready!")
        print("💡 The only issue is adam_atan2_backend, which we can work around.")
        return True
    else:
        print("\n❌ Environment has issues that need fixing.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

