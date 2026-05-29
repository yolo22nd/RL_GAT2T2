import os
import shutil
import sys
import subprocess
import pandas as pd

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

WORK_DIR = os.path.expanduser("~/debug_v2_val_area")

def log(msg):
    print(f"[DEBUG] {msg}")

def run_compile(cmd):
    log(f"COMPILE: {cmd}")
    try:
        # 20s timeout, NO input (compiler doesn't need stdin)
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20.0)
        if res.returncode != 0:
            log(f"   ❌ FAILED (Code {res.returncode})")
            log(f"   STDERR: {res.stderr.decode().strip()[:500]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        log("   ❌ TIMEOUT (20s)")
        return False
    except Exception as e:
        log(f"   ❌ CRASH: {e}")
        return False

def main():
    log("🚀 STARTING V2 DEBUG (COMPILE TEST)")
    
    # 1. Setup Source
    c_src = os.path.join(FYP_ROOT, "compiler_space/algo_c/searching/binary_search.c")
    if not os.path.exists(c_src):
        log(f"❌ Source missing: {c_src}")
        return

    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    
    dest_c = os.path.join(WORK_DIR, "bench.c")
    shutil.copy(c_src, dest_c)
    log(f"Copied to {dest_c}")
    
    # 2. Check File Size
    size = os.path.getsize(dest_c)
    log(f"File Size: {size} bytes")

    # 3. Test O3 Compile
    exe_o3 = os.path.join(WORK_DIR, "o3")
    # Simple command first
    cmd = f"clang -O3 {dest_c} -lm -o {exe_o3}"
    
    if run_compile(cmd):
        log("✅ O3 Compiled Successfully.")
    else:
        log("❌ O3 Failed.")

if __name__ == "__main__":
    main()
