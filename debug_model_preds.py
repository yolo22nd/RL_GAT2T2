import torch
import pandas as pd
import numpy as np
import os
import sys
import pickle

# ================= SETUP =================
current_dir = os.path.dirname(os.path.abspath(__file__))
rl_dir = os.path.dirname(current_dir)
sys.path.append(rl_dir)

from final_model import ConditionalCompilerPolicy

FEATURES_FILE = os.path.join(current_dir, "data", "features_clean.csv")
MODEL_PATH = os.path.join(current_dir, "saved_models", "GAT2T_i2_long.pth")
ARTIFACTS_PATH = os.path.join(current_dir, "saved_models", "i0_artifacts.pkl")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    print("🔍 DEBUGGING MODEL PREDICTIONS")
    print("-" * 40)

    # 1. Load Artifacts
    print(f"Loading artifacts from: {ARTIFACTS_PATH}")
    with open(ARTIFACTS_PATH, "rb") as f:
        artifacts = pickle.load(f)
    
    vocab = artifacts["vocab"]
    input_dim = artifacts["input_dim"]
    inv_vocab = {v: k for k, v in vocab.items()}
    
    print(f"✅ Artifacts Loaded.")
    print(f"   Expected Input Dim: {input_dim}")
    print(f"   Vocab Size: {len(vocab)}")
    print(f"   Sample Vocab Keys: {list(vocab.keys())[:5]}")
    
    # 2. Load Data
    print(f"\nLoading Data from: {FEATURES_FILE}")
    df = pd.read_csv(FEATURES_FILE)
    
    # Smart Feature Selection
    meta_cols = ['benchmark_name', 'key', 'source_path', 'local_path']
    feat_cols = [c for c in df.columns if c not in meta_cols]
    print(f"   CSV Feature Columns: {len(feat_cols)}")
    
    if len(feat_cols) != input_dim:
        print(f"   ⚠️ DIMENSION MISMATCH: Model wants {input_dim}, CSV has {len(feat_cols)}")
    
    # 3. Load Model
    print("\nLoading Model...")
    model = ConditionalCompilerPolicy(
        input_dim=input_dim,
        vocab_size=len(vocab),
        hidden_dim=256,
        dec_layers=4,
        heads=4,
        dropout=0.0,
        max_len=25
    ).to(DEVICE)
    
    # Load weights directly (ConditionalCompilerPolicy doesn't need adapter fix)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✅ Model Loaded.")

    # 4. Run Prediction on First 5 Benchmarks
    print("\n🔮 RUNNING INFERENCE ON FIRST 5 SAMPLES")
    print("-" * 60)
    
    for i in range(min(5, len(df))):
        row = df.iloc[i]
        name = row['benchmark_name']
        
        # Prepare Features
        feats = row[feat_cols].values.astype(np.float32)
        feats = np.nan_to_num(feats)
        
        # Check alignment with scaler
        scaler_mean = artifacts['scaler_mean']
        if len(feats) < len(scaler_mean):
            feats = np.pad(feats, (0, len(scaler_mean) - len(feats)))
        elif len(feats) > len(scaler_mean):
            feats = feats[:len(scaler_mean)]
            
        # Normalize
        norm_feats = (feats - scaler_mean) / artifacts['scaler_scale']
        norm_feats = norm_feats.astype(np.float32)
        
        feat_tensor = torch.tensor(norm_feats).unsqueeze(0).to(DEVICE)
        
        # Prepare dummy target_speedup (default to 1.0)
        target_speedup = torch.tensor([[1.3]], dtype=torch.float32).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            # Call model with forward() which will trigger generate()
            output = model(feat_tensor, target_speedup)
            
            # Get token IDs from logits
            token_ids = output.argmax(dim=-1).squeeze().cpu().numpy()
        
        # Decode
        if token_ids.ndim == 0: 
            token_ids = np.array([token_ids.item()])
        
        decoded = []
        raw_tokens = []
        for tid in token_ids:
            tid = int(tid)
            raw_tokens.append(tid)
            word = inv_vocab.get(tid, "<?>")
            if word == "<SOS>": continue
            if word == "<EOS>": break
            decoded.append(word)
            
        print(f"Bench: {name}")
        print(f"  Raw IDs: {raw_tokens}")
        print(f"  Decoded: {decoded}")
        if len(decoded) == 0:
            print("  ⚠️ WARNING: Empty Sequence Predicted!")
        print("-" * 20)

if __name__ == "__main__":
    main()
