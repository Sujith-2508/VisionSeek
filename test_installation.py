#!/usr/bin/env python3
"""
Test script to verify VisionSeek installation and dependencies.
"""

import sys
import importlib

def test_import(module_name, package_name=None):
    """Test if a module can be imported."""
    try:
        if package_name:
            module = importlib.import_module(module_name, package_name)
        else:
            module = importlib.import_module(module_name)
        print(f"✓ {module_name} - OK")
        return True
    except ImportError as e:
        print(f"✗ {module_name} - FAILED: {e}")
        return False

def main():
    """Test all required dependencies."""
    print("Testing VisionSeek installation...")
    print("=" * 50)
    
    # Test external dependencies
    external_deps = [
        "cv2",  # OpenCV
        "torch",  # PyTorch
        "torchvision",  # TorchVision
        "numpy",  # NumPy
        "PIL",  # Pillow
        "sklearn",  # scikit-learn
        "tqdm",  # tqdm
    ]
    
    external_ok = True
    for dep in external_deps:
        if not test_import(dep):
            external_ok = False
    
    print("\n" + "=" * 50)
    
    # Test internal modules
    internal_deps = [
        "video_enhancer",
        "object_detector", 
        "re_id_model",
    ]
    
    internal_ok = True
    for dep in internal_deps:
        if not test_import(dep):
            internal_ok = False
    
    print("\n" + "=" * 50)
    
    # Test main application
    try:
        from VisionSeek import VisionSeek
        print("✓ VisionSeek main application - OK")
        main_ok = True
    except ImportError as e:
        print(f"✗ VisionSeek main application - FAILED: {e}")
        main_ok = False
    
    print("\n" + "=" * 50)
    
    # Summary
    if external_ok and internal_ok and main_ok:
        print("🎉 All tests passed! VisionSeek is ready to use.")
        print("\nYou can now run VisionSeek with:")
        print("python VisionSeek.py --video_path <video_file> --image_path <image_file>")
    else:
        print("❌ Some tests failed. Please check the installation.")
        if not external_ok:
            print("\nTo install missing external dependencies, run:")
            print("pip install -r requirements.txt")
        if not internal_ok:
            print("\nInternal modules are missing. Please ensure all files are present.")
        if not main_ok:
            print("\nMain application file is missing or has errors.")

if __name__ == "__main__":
    main()

