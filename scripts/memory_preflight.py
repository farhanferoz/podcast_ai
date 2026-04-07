#!/usr/bin/env python3
import psutil
import sys

def check_memory(required_gb=15.0):
    """Check if available system RAM is above the required threshold."""
    mem = psutil.virtual_memory()
    available_gb = mem.available / (1024**3)
    
    print(f"System memory check:")
    print(f"  Total:     {mem.total / (1024**3):.1f} GB")
    print(f"  Available: {available_gb:.1f} GB")
    print(f"  Required:  {required_gb:.1f} GB")
    
    if available_gb < required_gb:
        print(f"\n[ERROR] Not enough available RAM to safely start training.")
        print(f"Please close more background applications (e.g. Brave, excess IDE instances).")
        return False
    
    print(f"\n[OK] Memory safety check passed. Starting training...")
    return True

if __name__ == "__main__":
    req = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    if not check_memory(req):
        sys.exit(1)
    sys.exit(0)
