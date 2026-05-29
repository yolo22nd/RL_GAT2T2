import pickle
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_PATH = os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl")
FEATURES_FILE = os.path.join(CURRENT_DIR, "data", "features_clean.csv")

def main():
    print("🚑 PATCHING ARTIFACTS FOR V2 (402 Dims)")
    
    # 1. Load Data
    print(f"   Loading Features: {FEATURES_FILE}")
    df = pd.read_csv(FEATURES_FILE)
    
    # Filter numeric columns (exclude metadata)
    meta_cols = ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
    feat_cols = [c for c in df.columns if c not in meta_cols and not c.startswith('Unnamed')]
    
    print(f"   Feature Columns: {len(feat_cols)}")
    
    # 2. Fit New Scaler
    print("   Fitting new scaler...")
    raw_X = df[feat_cols].values
    raw_X = pd.to_numeric(raw_X.flatten(), errors='coerce').reshape(raw_X.shape)
    raw_X = np.nan_to_num(raw_X).astype(np.float32)
    
    scaler = StandardScaler()
    scaler.fit(raw_X)
    
    # 3. Load Old Artifacts
    with open(ARTIFACTS_PATH, "rb") as f:
        artifacts = pickle.load(f)
        
    print(f"   Old Input Dim: {artifacts['input_dim']}")
    
    # 4. Update
    artifacts['scaler_mean'] = scaler.mean_.astype(np.float32)
    artifacts['scaler_scale'] = scaler.scale_.astype(np.float32)
    artifacts['input_dim'] = len(feat_cols)
    
    print(f"   New Input Dim: {artifacts['input_dim']}")
    
    # 5. Save
    with open(ARTIFACTS_PATH, "wb") as f:
        pickle.dump(artifacts, f)
        
    print("✅ Artifacts Patched Successfully.")

if __name__ == "__main__":
    main()
