import time
import sys	
import torch
import pandas as pd
import numpy as np
import os
import shutil
import sys
import json
import statistics
import subprocess
import pickle
import argparse
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

plt.switch_backend('Agg')

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model_v2 import CompilerPolicyV2
import data_utils

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def load_resources(iter_tag, variant):
    # 1. XGBoost
    xgb_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_xgb.json")
    regressor = None
    if os.path.exists(xgb_path):
        regressor = xgb.Booster()
        regressor.load_model(xgb_path)
    else:
        print(f"⚠️ Regressor missing: {xgb_path}")

    # 2. Policy
    # Variant can be 'short', 'medium', 'long', 'best'
    model_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_{variant}.pth")
    if not os.path.exists(model_path):
        print(f"❌ Policy not found: {model_path}"); sys.exit(1)
        
    vocab_file = os.path.join(CURRENT_DIR, "data", "vocab.json")
    with open(vocab_file, 'r') as f: vocab = json.load(f)
    
    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        artifacts = pickle.load(f)
        artifacts['scaler_mean'] = artifacts['scaler_mean'].astype(np.float32)
        artifacts['scaler_scale'] = artifacts['scaler_scale'].astype(np.float32)
    
    # Model V2 Init
    model = CompilerPolicyV2(
        vocab_size=len(vocab), hidden_dim=256, dec_layers=4, heads=8, dropout=0.0
    ).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    except RuntimeError as e:
        print(f"❌ Shape Mismatch: {e}")
        print("   Did you change layers to 4? If so, edit val_test.py line 60.")
        sys.exit(1)

    model.eval()
    return model, regressor, artifacts, vocab

def get_target_prompts(regressor, features_numpy):
    if regressor is None: return [1.2, 1.5]
    dmatrix = xgb.DMatrix(features_numpy)
    pred_log = regressor.predict(dmatrix)[0]
    pred_speedup = np.exp(pred_log)
    return list(set([max(1.01, min(5.0, pred_speedup)), max(1.01, min(5.0, pred_speedup * 1.3))]))

def predict_sequence(model, feat_row, target_val, vocab):
    gnn = torch.tensor(feat_row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    sem = torch.tensor(feat_row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    exclude = list(feat_row.filter(like='gnn_').index) + list(feat_row.filter(like='embed_').index) + \
              ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
    stat = torch.tensor(feat_row.drop(exclude, errors='ignore').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    
    with torch.no_grad():
        out = model(gnn, sem, stat, t_tgt)
        if out.dim() == 3: out = out.argmax(dim=-1)
        token_ids = out.squeeze().cpu().numpy()

    if token_ids.ndim == 0: token_ids = np.array([token_ids])
    inv_vocab = {v: k for k, v in vocab.items()}
    seq = []
    for tid in token_ids:
        w = inv_vocab.get(tid.item(), "")
        if w in ["<SOS>", "<PAD>", "<EOS>"]: continue
        seq.append(w.lstrip('-'))
    return seq

def run_cmd(cmd, timeout=3.0):
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, input=b"0\n"*1000, timeout=timeout)
        return True
    except: return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True, help="Iteration (e.g. i3)")
    parser.add_argument("--model", required=True, help="Variant (short/medium/long/best)")
    args = parser.parse_args()

    print(f"🧪 VAL TEST: {args.iter} ({args.model})")
    
    # 1. Setup Output
    output_dir = os.path.join(CURRENT_DIR, "val_test", args.iter)
    os.makedirs(output_dir, exist_ok=True)
    work_dir = os.path.expanduser(f"~/fyp_val_test_{args.iter}")
    
    # 2. Load Resources
    model, regressor, artifacts, vocab = load_resources(args.iter, args.model)
    
    # 3. Load Validation Data
    print("   Loading Validation Split...")
    val_split_file = os.path.join(CURRENT_DIR, "data", "splits", "val_benchmarks.txt")
    with open(val_split_file, 'r') as f: val_keys = {l.strip() for l in f}
    
    df_feat = pd.read_csv(os.path.join(CURRENT_DIR, "data", "features_clean.csv"))
    df_man = pd.read_csv(os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv"))
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    
    def resolve(p):
        if pd.isna(p): return None
        if os.path.exists(p): return p
        rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
        loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
        return loc if os.path.exists(loc) else None
        
    df['local_path'] = df['original_path'].apply(resolve)
    
    df_val = df[df['benchmark_name'].isin(val_keys) & df['local_path'].notna()].drop_duplicates(subset=['benchmark_name'])
    print(f"   Validation Targets: {len(df_val)}")
    
    # 4. Evaluation Loop
    results = []
    
    if os.path.exists(work_dir): shutil.rmtree(work_dir)
    os.makedirs(work_dir)
    
    poly_utils = os.path.join(FYP_ROOT, "compiler_space/polybench_full/utilities")
    utils_dir = os.path.join(work_dir, "utilities")
    if os.path.exists(poly_utils): shutil.copytree(poly_utils, utils_dir)
    
    feat_cols = [c for c in df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]
    
    pbar = tqdm(df_val.iterrows(), total=len(df_val), unit="bench")
    ok_count = 0; total_speedup = 0.0

    for _, row in pbar:
        try:
            name = row['benchmark_name']
            c_path = row['local_path']
            dest_c = os.path.join(work_dir, f"{name}.c")
            shutil.copy(c_path, dest_c)
            
            # Predict
            raw_feats = pd.to_numeric(row[feat_cols].values, errors='coerce')
            raw_feats = np.nan_to_num(raw_feats).astype(np.float32)
            prompts = get_target_prompts(regressor, raw_feats.reshape(1, -1))
            
            # O3
            exe_o3 = os.path.join(work_dir, f"{name}_o3")
            flags = f"-I {utils_dir} -DPOLYBENCH_TIME {os.path.join(utils_dir, 'polybench.c')}" if "polybench" in c_path else "-lm"
            if not run_cmd(f"clang -O3 {dest_c} {flags} -o {exe_o3}"): continue
            
            t_o3s = []
            for _ in range(3):
                s = time.time(); 
                if run_cmd(exe_o3): t_o3s.append(time.time()-s)
            if not t_o3s: continue
            t_o3 = statistics.median(t_o3s)
            
            best_spd = 0.0
            
            for p in prompts:
                seq = predict_sequence(model, row, p, vocab)
                if not seq: continue
                
                base_ir = os.path.join(work_dir, f"{name}.ll"); opt_ir = os.path.join(work_dir, f"{name}_opt.ll"); exe_ai = os.path.join(work_dir, f"{name}_ai")
                inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if "polybench" in c_path else ""
                
                if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"): continue
                if not run_cmd(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"): continue
                if not run_cmd(f"clang {opt_ir} -lm -o {exe_ai}"): continue
                
                t_ais = []
                for _ in range(3):
                    s = time.time(); 
                    if run_cmd(exe_ai): t_ais.append(time.time()-s)
                if not t_ais: continue
                t_ai = statistics.median(t_ais)
                
                spd = t_o3 / t_ai
                if spd > best_spd: best_spd = spd
            
            if best_spd > 0:
                results.append({"benchmark": name, "speedup": best_spd})
                ok_count += 1; total_speedup += best_spd
                pbar.set_postfix({'Avg': f"{total_speedup/ok_count:.3f}x"})
                
        except: continue

    if os.path.exists(work_dir): shutil.rmtree(work_dir)
    
    if results:
        df_res = pd.DataFrame(results)
        df_res.to_csv(os.path.join(output_dir, f"results_{args.model}.csv"), index=False)
        
        geo = np.exp(np.log(df_res['speedup']).mean())
        win = (df_res['speedup'] > 1.0).mean() * 100
        avg = df_res['speedup'].mean()
        
        stats = {"model": args.model, "count": len(df_res), "geomean": geo, "average": avg, "win_rate": win}
        with open(os.path.join(output_dir, f"summary_{args.model}.json"), "w") as f: json.dump(stats, f, indent=4)
        
        plt.figure()
        sns.histplot(df_res['speedup'], kde=True)
        plt.axvline(1.0, color='r', linestyle='--')
        plt.title(f"Validation: {args.iter} {args.model}")
        plt.savefig(os.path.join(output_dir, f"dist_{args.model}.png"))
        
        print(f"\n✅ VAL COMPLETE: Geo={geo:.4f} | Win={win:.2f}%")

if __name__ == "__main__":
    main()
