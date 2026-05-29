import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split

# ================= CONFIGURATION =================
# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

# Inputs
MANIFEST_FILE = os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv")
RAW_FEATURES = os.path.join(CURRENT_DIR, "data", "features_v3_14k.csv") 
if not os.path.exists(RAW_FEATURES):
    RAW_FEATURES = os.path.join(CURRENT_DIR, "data", "features.csv")

RAW_LABELS = os.path.join(CURRENT_DIR, "data", "initial_labels.csv")

# Outputs
OUTPUT_DIR = os.path.join(CURRENT_DIR, "data")
SPLIT_DIR = os.path.join(OUTPUT_DIR, "splits")
CLEAN_FEATURES = os.path.join(OUTPUT_DIR, "features_clean.csv")
# Saving as 'complete' so training script knows it has everything
ALL_LABELS = os.path.join(OUTPUT_DIR, "i0_labels_complete.csv") 

def main():
    print("🔄 STARTING DATASET RESET FOR i0 (ROBUST)")
    print("-" * 50)
    
    # 1. Load the Survivors (Clean Manifest)
    print(f"Loading Manifest: {MANIFEST_FILE}")
    df_manifest = pd.read_csv(MANIFEST_FILE)
    survivors = set(df_manifest['benchmark_name'].unique())
    print(f"✅ Survivors (OK Files): {len(survivors)}")

    # 2. Filter Features
    print(f"\nLoading Features: {RAW_FEATURES}")
    df_feat = pd.read_csv(RAW_FEATURES)
    
    # Keep only rows that are in survivors
    df_feat_clean = df_feat[df_feat['benchmark_name'].isin(survivors)].copy()
    
    # Reset index and deduplicate
    df_feat_clean = df_feat_clean.drop_duplicates(subset=['benchmark_name'])
    print(f"   Clean Feature Count: {len(df_feat_clean)}")
    
    # Save Clean Features
    df_feat_clean.to_csv(CLEAN_FEATURES, index=False)
    print(f"💾 Saved clean features to: {CLEAN_FEATURES}")

    # 3. Generate Splits (70/10/20)
    print("\nGenerating Splits...")
    all_benchmarks = df_feat_clean['benchmark_name'].tolist()
    
    # Stratified split is hard without classes, so we do random
    train, test = train_test_split(all_benchmarks, test_size=0.2, random_state=42)
    train, val = train_test_split(train, test_size=0.125, random_state=42) # 0.125 of 0.8 is 0.1 total
    
    print(f"   Train: {len(train)}")
    print(f"   Val:   {len(val)}")
    print(f"   Test:  {len(test)}")
    
    os.makedirs(SPLIT_DIR, exist_ok=True)
    with open(os.path.join(SPLIT_DIR, "train_benchmarks.txt"), "w") as f: f.write("\n".join(train))
    with open(os.path.join(SPLIT_DIR, "val_benchmarks.txt"), "w") as f: f.write("\n".join(val))
    with open(os.path.join(SPLIT_DIR, "test_benchmarks.txt"), "w") as f: f.write("\n".join(test))
    
    # 4. Prepare i0 Training Data (Labels)
    print("\nPreparing i0 Labels...")
    if not os.path.exists(RAW_LABELS):
        print("❌ CRITICAL: initial_labels.csv not found!")
        return

    df_labels = pd.read_csv(RAW_LABELS)
    print(f"   Raw Labels: {len(df_labels)}")
    
    # Filter 1: Must be in Survivors (Clean Manifest)
    # We DO NOT filter by Train split here. We keep ALL valid labels.
    # The training script will decide what to use for Train vs Val.
    df_valid_labels = df_labels[df_labels['benchmark_name'].isin(survivors)].copy()
    print(f"   Labels mapping to Clean Files: {len(df_valid_labels)}")
    
    # Filter 2: Sort by Speedup
    df_valid_labels = df_valid_labels.sort_values(by=['benchmark_name', 'speedup'], ascending=[True, False])
    
    # Filter 3: Relaxed Rules for Volume
    # Keep Top 3 sequences per benchmark if speedup > 1.0
    df_good = df_valid_labels[df_valid_labels['speedup'] >= 1.0]
    df_final = df_good.groupby('benchmark_name').head(3).reset_index(drop=True)
    
    print(f"   Final Dataset Size (Top-3 per Bench, >1.0): {len(df_final)}")
    
    # Save
    df_final.to_csv(ALL_LABELS, index=False)
    print(f"💾 Saved COMPLETE training targets to: {ALL_LABELS}")
    
    print("-" * 50)
    print("✅ PREP COMPLETE. Run training now.")

if __name__ == "__main__":
    main()