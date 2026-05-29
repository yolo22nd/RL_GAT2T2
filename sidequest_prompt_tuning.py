import torch
import pandas as pd
import numpy as np
import os
import shutil
import sys
import json
import time
import sys
import statistics
import subprocess
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

plt.switch_backend('Agg')

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, "data")
MODEL_DIR = os.path.join(CURRENT_DIR, "saved_models")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results_prompt_tuning")
os.makedirs(RESULTS_DIR, exist_ok=True)

import data_utils
from final_model_v2 import CompilerPolicyV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = os.path.expanduser(f"~/prompt_tuning_{int(time.time())}")
POLYBENCH_UTILS = os.path.join(os.path.dirname(os.path.dirname(CURRENT_DIR)), "compiler_space/polybench_full/utilities")
FYP_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

# SCALES TO TEST
SCALES = [0.8, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
MODEL_NAME = "GAT2T_i4_600" # Ensure this file exists

# ================= HELPERS =================
def load_resources():
    # Load Artifacts
    with open(os.path.join(MODEL_DIR, "i0_artifacts.pkl"), "rb") as f: art = pickle.load(f)
    art['scaler_mean'] = art['scaler_mean'].astype(np.float32)
    art['scaler_scale'] = art['scaler_scale'].astype(np.float32)
    
    # Load Regressor
    reg = xgb.Booster()
    reg.load_model(os.path.join(MODEL_DIR, "GAT2T_i3_xgb.json")) # Use latest regressor
    
    # Load Policy
    model = CompilerPolicyV2(
        vocab_size=len(art['vocab']), hidden_dim=256, dec_layers=4, heads=8, dropout=0.0
    ).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"{MODEL_NAME}.pth"), map_location=DEVICE))
    model.eval()
    
    return model, reg, art

def predict_sequence(model, feat_row, target_val, vocab):
    gnn = torch.tensor(feat_row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    sem = torch.tensor(feat_row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    exclude = list(feat_row.filter(like='gnn_').index) + list(feat_row.filter(like='embed_').index) + \
              ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
    stat = torch.tensor(feat_row.drop(exclude, errors='ignore').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    
    with torch.no_grad():
        out = model(gnn, sem, stat, t_tgt)
        toks = out.argmax(2).squeeze().cpu().numpy()
    
    if toks.ndim == 0: toks = np.array([toks])
    inv_vocab = {v: k for k, v in vocab.items()}
    seq = []
    for t in toks:
        w = inv_vocab.get(t, "")
        if w in ["<SOS>", "<PAD>", "<EOS>"]: continue
        seq.append(w.lstrip('-'))
    return seq

def run_cmd(cmd):
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, input=b"0\n"*1000, timeout=3.0)
        return True
    except: return False

# ================= MAIN =================
def main():
    print(f"🎚️ PROMPT TUNING: {MODEL_NAME}")
    print(f"   Scales: {SCALES}")
    
    model, reg, art = load_resources()
    
    # Load Validation Data
    df_feat = pd.read_csv(os.path.join(DATA_DIR, "features_clean.csv"))
    df_man = pd.read_csv(os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv"))
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    
    with open(os.path.join(DATA_DIR, "splits/val_benchmarks.txt"), 'r') as f:
        val_keys = {l.strip() for l in f}
    
    def resolve(p):
        if pd.isna(p): return None
        if os.path.exists(p): return p
        rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
        loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
        return loc if os.path.exists(loc) else None
    
    df['local_path'] = df['original_path'].apply(resolve)
    df_val = df[df['benchmark_name'].isin(val_keys) & df['local_path'].notna()].drop_duplicates('benchmark_name').sample(5, random_state=42)
    
    print(f"   Testing on {len(df_val)} files...")
    
    # Setup Env
    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR)
    utils_dst = os.path.join(WORK_DIR, "utilities")
    if os.path.exists(POLYBENCH_UTILS): shutil.copytree(POLYBENCH_UTILS, utils_dst)

    # STORAGE
    # benchmark -> scale -> speedup
    results_map = {bench: {s: 0.0 for s in SCALES} for bench in df_val['benchmark_name']}
    
    feat_cols = [c for c in df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]
    
    # LOOP
    for _, row in tqdm(df_val.iterrows(), total=len(df_val), unit="bench"):
        try:
            name = row['benchmark_name']
            c_path = row['local_path']
            dest_c = os.path.join(WORK_DIR, f"{name}.c")
            shutil.copy(c_path, dest_c)
            
            # O3
            exe_o3 = os.path.join(WORK_DIR, f"{name}_o3")
            flags = f"-I {utils_dst} -DPOLYBENCH_TIME {os.path.join(utils_dst, 'polybench.c')}" if "polybench" in c_path else "-lm"
            if not run_cmd(f"clang -O3 {dest_c} {flags} -o {exe_o3}"): continue
            
            t_o3s = []
            for _ in range(3):
                s = time.time(); 
                if run_cmd(exe_o3): t_o3s.append(time.time()-s)
            if not t_o3s: continue
            t_o3 = statistics.median(t_o3s)
            
            # GET PREDICTED SPEEDUP BASE
            raw_feats = row[feat_cols].values.astype(np.float32)
            dmat = xgb.DMatrix(raw_feats.reshape(1, -1))
            base_pred = np.exp(reg.predict(dmat)[0])
            
            # TEST SCALES
            for s in SCALES:
                target = max(1.01, min(5.0, base_pred * s))
                seq = predict_sequence(model, row, target, art['vocab'])
                if not seq: continue
                
                base_ir = os.path.join(WORK_DIR, f"{name}_{s}.ll"); opt_ir = os.path.join(WORK_DIR, f"{name}_{s}_opt.ll"); exe_ai = os.path.join(WORK_DIR, f"{name}_{s}_ai")
                inc = f"-I {utils_dst} -DPOLYBENCH_TIME" if "polybench" in c_path else ""
                
                if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"): continue
                if not run_cmd(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"): continue
                if not run_cmd(f"clang {opt_ir} {flags} -o {exe_ai}"): continue
                
                t_ais = []
                for _ in range(3):
                    s = time.time(); 
                    if run_cmd(exe_ai): t_ais.append(time.time()-s)
                if not t_ais: continue
                t_ai = statistics.median(t_ais)
                
                results_map[name][s] = t_o3 / t_ai
                
        except Exception as e:
                    print(f"❌ Error on {name}: {e}") # ADD THIS
                    continue
        
    # ANALYSIS
    df_res = pd.DataFrame.from_dict(results_map, orient='index')
    df_res.index.name = 'benchmark'
    df_res.to_csv(os.path.join(RESULTS_DIR, "raw_scale_results.csv"))
    
    # Calculate Stats per Scale
    summary = []
    for s in SCALES:
        # Filter 0s (failed)
        valid = df_res[s][df_res[s] > 0]
        if valid.empty: continue
        
        geo = np.exp(np.log(valid).mean())
        win = (valid > 1.0).mean() * 100
        avg = valid.mean()
        summary.append({"scale": s, "geo": geo, "win": win, "avg": avg})
        
    df_sum = pd.DataFrame(summary)
    print("\n🏆 SCALE LEADERBOARD:")
    print(df_sum)
    df_sum.to_csv(os.path.join(RESULTS_DIR, "scale_summary.csv"), index=False)
    
    # Plot
    plt.figure(figsize=(10,6))
    sns.lineplot(data=df_sum, x='scale', y='win', marker='o', label='Win Rate')
    plt.ylabel("Win Rate (%)")
    plt.title("Performance vs Prompt Scale")
    plt.savefig(os.path.join(RESULTS_DIR, "scale_curve.png"))

if __name__ == "__main__":
    import time
    main()
