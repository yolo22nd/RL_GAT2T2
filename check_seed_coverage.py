import os
import json
import pandas as pd
import glob
from tqdm import tqdm

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, "data")
SEEDS_FILE = os.path.join(CURRENT_DIR, "dataset_14k_prep", "docker_context", "seed_sequences.json")
# If seed file location is different, adjust above line. 
# Usually it's in docker_context.

def clean_sequence(seq_str):
    if pd.isna(seq_str): return ""
    # GA saves as "a,b,c". Seeds might be ["-a", "-b"].
    # Normalize to simple list
    parts = str(seq_str).split(',')
    return [p.strip().lstrip('-') for p in parts if p.strip()]

def main():
    print("🕵️ SEED INJECTION AUDIT")
    print("-" * 40)
    
    # 1. Load Local Seeds
    # Path might need adjustment depending on where you ran the scheduler
    # Try finding it
    seed_path = "/mnt/x/DJ Sanghvi/FYP/dataset_14k_prep/docker_context/seed_sequences.json"
    if not os.path.exists(seed_path):
        print(f"❌ Seed file not found at {seed_path}")
        return
        
    print("   Loading local seeds...")
    with open(seed_path, 'r') as f:
        seeds_map = json.load(f)
    print(f"   Total Seeds Generated: {len(seeds_map)}")

    # 2. Find Harvested Results
    # Look for the latest harvest folder
    harvest_dirs = glob.glob(os.path.join(DATA_DIR, "harvest_*"))
    if not harvest_dirs:
        print("❌ No harvest directories found.")
        return
        
    # Pick the most recent one
    latest_harvest = max(harvest_dirs, key=os.path.getmtime)
    print(f"   Auditing Harvest: {os.path.basename(latest_harvest)}")
    
    csv_files = glob.glob(os.path.join(latest_harvest, "*.csv"))
    print(f"   Files to check: {len(csv_files)}")
    
    if len(csv_files) == 0:
        print("   ⚠️ No CSVs downloaded yet. Run harvester first!")
        return

    # 3. Compare
    matched = 0
    total_checked = 0
    random_starts = 0
    
    print("\n   Checking Gen 0 vs Seeds...")
    
    for fpath in tqdm(csv_files, unit="file"):
        try:
            bench_name = os.path.basename(fpath).replace("_ga.csv", "").replace("_ga_history.csv", "")
            
            if bench_name not in seeds_map:
                continue # Wasn't in training set?
                
            total_checked += 1
            expected_seed = [s.lstrip('-') for s in seeds_map[bench_name]]
            
            # Load CSV
            df = pd.read_csv(fpath)
            
            # Get Gen 0 rows
            gen0 = df[df['generation'] == 0]
            if gen0.empty: continue
            
            # Check if ANY sequence in Gen 0 matches the seed
            # (Remember we injected it into 50% of pop, but randoms exist too)
            found = False
            for _, row in gen0.iterrows():
                actual_seq = clean_sequence(row['sequence'])
                if actual_seq == expected_seed:
                    found = True
                    break
            
            if found:
                matched += 1
            else:
                random_starts += 1
                
        except Exception:
            pass

    # 4. Report
    print("-" * 40)
    print(f"✅ AUDIT COMPLETE")
    print(f"   Benchmarks Checked: {total_checked}")
    print(f"   Seeds Injected Successfully: {matched}")
    print(f"   Random Starts (Seed Missing): {random_starts}")
    
    if total_checked > 0:
        success_rate = (matched / total_checked) * 100
        print(f"   Success Rate: {success_rate:.2f}%")
        
        if success_rate < 10.0:
            print("\n❌ CRITICAL: Seeding failed massively. Check:")
            print("   1. Did you rebuild the docker image after generating seeds?")
            print("   2. Did cloud_ga_ir.py actually load the JSON?")
            print("   3. Is there a naming mismatch (bench_name vs JSON key)?")
        elif success_rate < 90.0:
            print("\n⚠️ WARNING: Some seeds missed. Likely naming mismatches or empty seeds.")
        else:
            print("\n✅ SEEDING LOOKS HEALTHY.")

if __name__ == "__main__":
    main()
