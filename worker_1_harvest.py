import os
import sys
import time
import json
import subprocess
import pandas as pd
import numpy as np
import glob
import argparse
from google.cloud import storage
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ================= CONFIGURATION =================
PROJECT_ID = "compiler-optimization-project"
REGION = "us-central1"
BUCKET_NAME = "compiler-data-bucket-om123"

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, "data")
SEEDS_FILE = os.path.join(CURRENT_DIR, "dataset_14k_prep", "docker_context", "seed_sequences.json")

# Constants
TOP_K = 5  # Keep top 5 unique sequences per benchmark
MIN_SPEEDUP = 1.01 # Only keep improvements > 1%

# ================= 1. JOB MONITORING =================
def get_job_state(job_id):
    try:
        cmd = [
            "gcloud", "batch", "jobs", "describe", job_id,
            "--location", REGION,
            "--format", "json"
        ]
        result = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        data = json.loads(result)
        return data.get("status", {}).get("state", "UNKNOWN")
    except subprocess.CalledProcessError:
        return "API_ERROR"

def wait_for_job(job_id):
    print(f"📡 LOCKED ON JOB: {job_id}")
    start_time = time.time()
    
    while True:
        state = get_job_state(job_id)
        elapsed_min = (time.time() - start_time) / 60
        sys.stdout.write(f"\r   ⏳ Status: {state:<15} | Runtime: {elapsed_min:.1f} min")
        sys.stdout.flush()
        
        if state in ["SUCCEEDED", "FAILED", "CANCELLED"]:
            print(f"\n   ✅ Job finished with state: {state}")
            return state == "SUCCEEDED"
        
        if state == "API_ERROR":
            time.sleep(60) # Backoff
        else:
            time.sleep(60)

# ================= 2. DATA HARVESTING =================
def download_blob(args):
    blob, dest_path = args
    try:
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0: return True
        blob.download_to_filename(dest_path)
        return True
    except: return False

def harvest_from_cloud(iter_tag):
    print(f"\n🚜 HARVESTING: {iter_tag}")
    local_dir = os.path.join(DATA_DIR, f"harvest_{iter_tag}")
    os.makedirs(local_dir, exist_ok=True)
    
    try:
        client = storage.Client(project=PROJECT_ID)
        blobs = list(client.bucket(BUCKET_NAME).list_blobs(prefix=f"ga_results_{iter_tag}/"))
        csv_blobs = [b for b in blobs if b.name.endswith(".csv")]
        
        if not csv_blobs:
            print("   ❌ No files found in bucket.")
            return None

        print(f"   Found {len(csv_blobs)} files. Downloading...")
        tasks = [(b, os.path.join(local_dir, os.path.basename(b.name))) for b in csv_blobs]
        
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(tqdm(ex.map(download_blob, tasks), total=len(tasks), unit="file"))
            
        return local_dir
    except Exception as e:
        print(f"   ❌ Cloud Error: {e}")
        return None

# ================= 3. SEED AUDIT =================
def audit_seeds(harvest_dir):
    # Try to find seed file in likely locations
    seed_locs = [
        SEEDS_FILE,
        os.path.join(DATA_DIR, "seed_sequences.json"),
        "/mnt/x/DJ Sanghvi/FYP/dataset_14k_prep/docker_context/seed_sequences.json"
    ]
    
    seeds = {}
    for p in seed_locs:
        if os.path.exists(p):
            with open(p, 'r') as f: seeds = json.load(f)
            break
            
    if not seeds:
        print("   ⚠️ Seeds file not found. Skipping audit.")
        return

    print("\n🕵️ AUDITING SEED INJECTION...")
    csvs = glob.glob(os.path.join(harvest_dir, "*.csv"))
    matched = 0
    total = 0
    
    for fpath in tqdm(csvs, unit="file"):
        try:
            name = os.path.basename(fpath).replace("_ga.csv", "").replace("_ga_history.csv", "")
            if name not in seeds: continue
            
            total += 1
            expected = [s.lstrip('-') for s in seeds[name]]
            df = pd.read_csv(fpath)
            gen0 = df[df['generation'] == 0]
            
            # Check for seed presence
            found = any([s.lstrip('-') for s in str(row['sequence']).split(',')] == expected for _, row in gen0.iterrows())
            if found: matched += 1
        except: pass

    rate = (matched / total * 100) if total else 0
    print(f"   Success Rate: {rate:.2f}% ({matched}/{total})")

# ================= 4. MERGE & REFINE =================
def process_data(harvest_dir, iter_tag, prev_data_file=None):
    print("\n🔬 REFINING DATASET")
    
    # 1. Load New Data
    new_data = []
    csvs = glob.glob(os.path.join(harvest_dir, "*.csv"))
    
    for fpath in tqdm(csvs, unit="bench"):
        try:
            df = pd.read_csv(fpath)
            if df.empty: continue
            
            # Extract top K unique sequences
            # Filter for positive speedups first
            good_df = df[df['speedup'] >= MIN_SPEEDUP].copy()
            if good_df.empty: continue
            
            # Sort desc
            good_df = good_df.sort_values('speedup', ascending=False)
            
            # Deduplicate by sequence string
            good_df = good_df.drop_duplicates(subset=['sequence'])
            
            # Take Top K
            top_k = good_df.head(TOP_K)
            
            name = os.path.basename(fpath).replace("_ga.csv", "").replace("_ga_history.csv", "")
            
            for _, row in top_k.iterrows():
                new_data.append({
                    "benchmark_name": name,
                    "opt_sequence": row['sequence'],
                    "speedup": row['speedup'],
                    "reward": np.log(row['speedup']), # Log Reward
                    "iteration": iter_tag
                })
        except: pass

    df_new = pd.DataFrame(new_data)
    print(f"   Extracted {len(df_new)} high-quality samples from {iter_tag}")

    # 2. Merge with History
    if prev_data_file and os.path.exists(prev_data_file):
        print(f"   Merging with previous: {os.path.basename(prev_data_file)}")
        df_old = pd.read_csv(prev_data_file)
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_combined = df_new

    # 3. Global Deduplication
    # If same benchmark has same sequence, keep the one (should be same speedup approx)
    # Actually, we want to keep Top-K GLOBAL best for each benchmark
    print("   Global Filtering (Top-K per Benchmark)...")
    
    df_combined = df_combined.sort_values('speedup', ascending=False)
    df_final = df_combined.groupby('benchmark_name').head(TOP_K).reset_index(drop=True)
    
    # Stats
    avg_spd = df_final['speedup'].mean()
    count = len(df_final)
    
    print(f"\n📊 FINAL DATASET STATS:")
    print(f"   Total Samples: {count}")
    print(f"   Avg Speedup:   {avg_spd:.4f}x")
    
    out_file = os.path.join(DATA_DIR, f"rl_data_cumulative_{iter_tag}.csv")
    df_final.to_csv(out_file, index=False)
    print(f"   💾 Saved: {out_file}")
    return out_file

# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", required=True, help="Cloud Batch Job ID")
    parser.add_argument("--iter", required=True, help="Current Iteration Tag (e.g., i2)")
    parser.add_argument("--prev_data", default=None, help="Previous cumulative CSV path")
    args = parser.parse_args()

    # 1. Wait
    if not wait_for_job(args.job_id):
        print("⚠️ Job failed. Harvesting partials...")

    # 2. Harvest
    harvest_dir = harvest_from_cloud(args.iter)
    if not harvest_dir: sys.exit(1)

    # 3. Audit
    audit_seeds(harvest_dir)

    # 4. Process
    process_data(harvest_dir, args.iter, args.prev_data)

if __name__ == "__main__":
    main()
