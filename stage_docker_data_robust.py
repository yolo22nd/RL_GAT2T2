import os
import shutil
import glob
from tqdm import tqdm

# ================= CONFIGURATION =================
# Paths relative to this script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) # .../RL/RL_GAT2T
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

# Inputs
TRAIN_SPLIT_FILE = os.path.join(CURRENT_DIR, "data", "splits", "train_benchmarks.txt")
SOURCE_IR_DIR = os.path.join(FYP_ROOT, "IR_Dataset")

# Output (The Docker Build Context)
DOCKER_CTX = os.path.join(FYP_ROOT, "dataset_14k_prep", "docker_context")
TARGET_IR_DIR = os.path.join(DOCKER_CTX, "ir_files")

def main():
    print("📦 ROBUST DATA STAGING")
    print(f"   Source: {SOURCE_IR_DIR}")
    print(f"   Target: {TARGET_IR_DIR}")
    print("-" * 40)

    # 1. Load Train Split
    if not os.path.exists(TRAIN_SPLIT_FILE):
        print(f"❌ Error: Train split not found at {TRAIN_SPLIT_FILE}")
        return

    with open(TRAIN_SPLIT_FILE, 'r') as f:
        train_keys = {l.strip() for l in f if l.strip()}
    print(f"   Target Count from Split: {len(train_keys)}")

    # 2. Prepare Target Directory
    if os.path.exists(TARGET_IR_DIR):
        print("   Cleaning old data directory...")
        shutil.rmtree(TARGET_IR_DIR)
    os.makedirs(TARGET_IR_DIR)

    # 3. Copy Files
    print(f"   Starting copy process...")
    
    count = 0
    missing = 0
    missing_list = []

    # Pre-index source directory for speed & accuracy
    # Map 'normalized_name' -> 'actual_filename'
    print("   Indexing Source Directory...")
    source_map = {}
    for fname in os.listdir(SOURCE_IR_DIR):
        if fname.endswith(".ll"):
            # Logic: If file is "algo_c_bfs_44.ll", key is "algo_c_bfs_44"
            key = fname.replace(".ll", "")
            source_map[key] = fname
            # Also handle potential duplicates or fuzzy matches if needed
            # For now, strict mapping is safer to debug

    print(f"   Found {len(source_map)} .ll files in Source.")

    # Copy Loop
    for key in tqdm(train_keys, unit="file"):
        src_filename = None
        
        # Strategy 1: Exact Match
        if key in source_map:
            src_filename = source_map[key]
        else:
            # Strategy 2: Fuzzy Match (Slow but necessary for some naming conventions)
            # Check if key is a substring of any filename
            # This is slow, so we only do it if exact match fails
            for actual_name in source_map.keys():
                if key in actual_name:
                    src_filename = source_map[actual_name]
                    break
        
        if src_filename:
            src = os.path.join(SOURCE_IR_DIR, src_filename)
            dst = os.path.join(TARGET_IR_DIR, f"{key}.ll") # Rename to match key for simplicity
            shutil.copy2(src, dst)
            count += 1
        else:
            missing += 1
            missing_list.append(key)

    # 4. Final Verification
    print("-" * 40)
    print(f"✅ Staging Attempt Complete.")
    print(f"   Files in Split: {len(train_keys)}")
    print(f"   Files Copied:   {count}")
    print(f"   Missing:        {missing}")
    
    # Physical check
    actual_count = len(glob.glob(os.path.join(TARGET_IR_DIR, "*.ll")))
    print(f"   DISK CHECK:     {actual_count} files found in {TARGET_IR_DIR}")

    if missing > 0:
        print(f"\n⚠️  First 5 missing files: {missing_list[:5]}")
        print("   (Check if your IR_Dataset names match your split names)")

    if actual_count == len(train_keys):
        print("\nSUCCESS: Target matches Split exactly.")
    elif actual_count > 0:
        print(f"\nWARNING: Partial copy ({actual_count}/{len(train_keys)}). Proceed with caution.")
    else:
        print("\nFAILURE: No files copied.")

if __name__ == "__main__":
    main()
