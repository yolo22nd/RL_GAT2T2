import pandas as pd
import os
import random
import math

# ================= CONFIGURATION =================
ROOT_DIR = "/mnt/x/DJ Sanghvi/FYP"
DATA_DIR = os.path.join(ROOT_DIR, "RL/RL_GAT2T/data")
OUTPUT_DIR = os.path.join(DATA_DIR, "splits")

# Input Files
FEATURES_CSV = os.path.join(DATA_DIR, "features.csv")         
LABELS_CSV = os.path.join(DATA_DIR, "initial_labels.csv")     

# Ratios (Must sum to 1.0)
RATIO_TRAIN = 0.7
RATIO_VAL = 0.1
RATIO_TEST = 0.2

def normalize(name):
    s = str(name)
    if '_' in s: s = s.split('_')[0]
    if s.isdigit(): return str(int(s))
    return s

def main():
    print("--- GENERATING PERMANENT DATA SPLITS (FIXED) ---")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load Data
    if not os.path.exists(FEATURES_CSV):
        print("Error: features.csv not found.")
        return

    df_all = pd.read_csv(FEATURES_CSV)
    df_labels = pd.read_csv(LABELS_CSV) if os.path.exists(LABELS_CSV) else pd.DataFrame(columns=['benchmark_name'])
    
    # Normalize keys
    df_all['key'] = df_all['benchmark_name'].apply(normalize)
    df_labels['key'] = df_labels['benchmark_name'].apply(normalize)
    
    # 2. Categorize Files
    all_benchmarks = df_all['benchmark_name'].tolist()
    labeled_keys = set(df_labels['key'].unique())
    
    # Separate into "Has Labels" and "No Labels"
    # We prefer to put 'No Labels' into Train/Val if possible, but if everything is labeled, we split labels.
    labeled_files = df_all[df_all['key'].isin(labeled_keys)]['benchmark_name'].tolist()
    unlabeled_files = df_all[~df_all['key'].isin(labeled_keys)]['benchmark_name'].tolist()
    
    total_count = len(all_benchmarks)
    target_train = int(total_count * RATIO_TRAIN)
    target_val = int(total_count * RATIO_VAL)
    target_test = total_count - target_train - target_val # Remainder ensures sum matches
    
    print(f"Total Files: {total_count}")
    print(f"Labeled: {len(labeled_files)} | Unlabeled: {len(unlabeled_files)}")
    print(f"Targets -> Train: {target_train}, Val: {target_val}, Test: {target_test}")
    
    # 3. Allocation Logic
    random.seed(42)
    random.shuffle(labeled_files)
    random.shuffle(unlabeled_files)
    
    train_set = []
    val_set = []
    test_set = []
    
    # Logic: Prioritize putting Labeled files into Train (Warm Start), 
    # but strictly enforce the Test size.
    
    if len(labeled_files) <= target_train:
        # Case A: We can fit all labeled files in Train
        train_set = labeled_files[:]
        
        # Fill the rest from Unlabeled
        remaining_train_slots = target_train - len(train_set)
        train_set.extend(unlabeled_files[:remaining_train_slots])
        
        # Split rest of Unlabeled into Val/Test
        pool = unlabeled_files[remaining_train_slots:]
        val_set = pool[:target_val]
        test_set = pool[target_val:]
        
    else:
        # Case B: Too many labeled files (Your current situation)
        # We MUST spill some labeled files into Val and Test
        print(">> Note: Labeled set is larger than Train target. Distributing labels to Test set.")
        
        train_set = labeled_files[:target_train]
        remaining_labeled = labeled_files[target_train:]
        
        # Merge remaining labeled with any unlabeled
        pool = remaining_labeled + unlabeled_files
        random.shuffle(pool)
        
        val_set = pool[:target_val]
        test_set = pool[target_val:]

    # 4. Save
    def save_list(name, data):
        path = os.path.join(OUTPUT_DIR, f"{name}.txt")
        with open(path, 'w') as f:
            for item in data:
                f.write(f"{item}\n")
        print(f"Saved {name}: {len(data)} items")

    save_list("train_benchmarks", train_set)
    save_list("val_benchmarks", val_set)
    save_list("test_benchmarks", test_set)
    
    print(f"\n✅ Splits Generated.")

if __name__ == "__main__":
    main()