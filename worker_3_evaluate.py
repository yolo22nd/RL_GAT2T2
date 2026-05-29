import time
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
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import OrderedDict

plt.switch_backend('Agg')

# ================= CONFIGURATION =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T.final_model import ConditionalCompilerPolicy
from RL_GAT2T.worker_2_train import SpeedupRegressor
import data_utils

WORK_DIR = os.path.expanduser(f"~/fyp_eval_master_{int(time.time())}")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def load_models(iter_tag, artifacts):
    reg_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_regressor.pth")
    regressor = SpeedupRegressor(artifacts['input_dim']).to(DEVICE)
    if os.path.exists(reg_path):
        try:
            regressor.load_state_dict(torch.load(reg_path, map_location=DEVICE))
            regressor.eval()
        except: regressor = None
    else: regressor = None
        
    def load_policy(suffix):
        path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_{suffix}.pth")
        if not os.path.exists(path): return None
        model = ConditionalCompilerPolicy(
            input_dim=artifacts['input_dim'], vocab_size=len(artifacts['vocab']),
            hidden_dim=256, dec_layers=4, heads=8, dropout=0.0
        ).to(DEVICE)
        try:
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.eval()
            return model
        except: return None

    return regressor, load_policy("short"), load_policy("long")

def get_target_prompts(regressor, features):
    defaults = [1.1, 1.5]
    if regressor is None: return defaults
    with torch.no_grad():
        t_in = torch.tensor(features).float().unsqueeze(0).to(DEVICE)
        pred_speedup = np.exp(regressor(t_in).item())
    return list(set([max(1.01, min(5.0, pred_speedup)), max(1.01, min(5.0, pred_speedup * 1.2))]))

def predict_sequence(model, features, target_val):
    t_in = torch.tensor(features).float().unsqueeze(0).to(DEVICE)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        state_emb = model.feature_proj(t_in).unsqueeze(1)
        reward_emb = model.reward_proj(t_tgt).unsqueeze(1)
        memory = torch.cat([state_emb, reward_emb], dim=1)
        out = model.generate(memory, 1)
        if out.dim() == 3: out = out.argmax(dim=-1)
        token_ids = out.squeeze().cpu().numpy()
    if token_ids.ndim == 0: token_ids = np.array([token_ids])
    return token_ids

def run_cmd(cmd, timeout=3.0):
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, input=b"0\n"*1000, timeout=timeout)
        return True
    except: return False

def evaluate_candidate(model, regressor, test_df, artifacts, poly_utils, output_dir, name_suffix):
    vocab = artifacts['vocab']; inv_vocab = {v: k for k, v in vocab.items()}
    feat_cols = [c for c in test_df.columns if c not in ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']]
    results = []
    
    # 1. Setup Environment ONCE
    if not os.path.exists(WORK_DIR): os.makedirs(WORK_DIR)
    utils_dir = os.path.join(WORK_DIR, "utilities")
    if os.path.exists(poly_utils) and not os.path.exists(utils_dir):
        shutil.copytree(poly_utils, utils_dir)

    pbar = tqdm(test_df.iterrows(), total=len(test_df), unit="bench")
    
    for _, row in pbar:
        try:
            name = row['benchmark_name']
            c_path = row['local_path']
            dest_c = os.path.join(WORK_DIR, f"{name}.c")
            shutil.copy(c_path, dest_c)
            
            raw_feats = pd.to_numeric(row[feat_cols].values, errors='coerce')
            raw_feats = np.nan_to_num(raw_feats).astype(np.float32)
            norm_feats = (raw_feats - artifacts['scaler_mean']) / artifacts['scaler_scale']
            
            exe_o3 = os.path.join(WORK_DIR, f"{name}_o3")
            flags = f"-I {utils_dir} -DPOLYBENCH_TIME {os.path.join(utils_dir, 'polybench.c')}" if "polybench" in c_path else "-lm"
            
            if not run_cmd(f"clang -O3 {dest_c} {flags} -o {exe_o3}"): continue
            
            t_o3s = []
            for _ in range(3):
                s = time.time(); 
                if run_cmd(exe_o3): t_o3s.append(time.time()-s)
            if not t_o3s: continue
            t_o3 = statistics.median(t_o3s)
            
            best_spd = 0.0; best_seq = ""
            prompts = get_target_prompts(regressor, norm_feats)
            
            for p in prompts:
                token_ids = predict_sequence(model, norm_feats, p)
                seq = []
                for tid in token_ids:
                    w = inv_vocab.get(tid.item(), "")
                    if w in ["<SOS>", "<PAD>"]: continue
                    if w == "<EOS>": break
                    seq.append(w.lstrip('-'))
                
                if not seq: continue 
                
                base_ir = os.path.join(WORK_DIR, f"{name}.ll")
                opt_ir = os.path.join(WORK_DIR, f"{name}_opt.ll")
                exe_ai = os.path.join(WORK_DIR, f"{name}_ai")
                inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if "polybench" in c_path else ""
                lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" if "polybench" in c_path else "-lm"
                
                if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"): continue
                if not run_cmd(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"): continue
                if not run_cmd(f"clang {opt_ir} {lnk} -o {exe_ai}"): continue
                
                t_ais = []
                for _ in range(3):
                    s = time.time(); 
                    if run_cmd(exe_ai): t_ais.append(time.time()-s)
                if not t_ais: continue
                t_ai = statistics.median(t_ais)
                
                spd = t_o3 / t_ai
                if spd > best_spd:
                    best_spd = spd; best_seq = ",".join(seq)
            
            if best_spd > 0: results.append({"benchmark": name, "speedup": best_spd, "seq": best_seq})
        except: continue

    if os.path.exists(WORK_DIR): shutil.rmtree(WORK_DIR)

    if not results: return 0.0, 0.0, 0.0, pd.DataFrame()
    df = pd.DataFrame(results)
    geo = np.exp(np.log(df['speedup']).mean())
    win = (df['speedup'] > 1.0).mean() * 100
    avg = df['speedup'].mean()
    
    # SAVE ARTIFACTS
    df.to_csv(os.path.join(output_dir, f"results_{name_suffix}.csv"), index=False)
    
    stats = {
        "model": name_suffix, "count": len(df), "geomean": geo, 
        "average": avg, "win_rate": win, "best_bench": df.loc[df['speedup'].idxmax(), 'benchmark']
    }
    with open(os.path.join(output_dir, f"summary_{name_suffix}.json"), "w") as f: json.dump(stats, f, indent=4)
    
    plt.figure()
    sns.histplot(df['speedup'], kde=True)
    plt.axvline(1.0, color='r', linestyle='--')
    plt.title(f"{name_suffix} (Win: {win:.1f}%)")
    plt.savefig(os.path.join(output_dir, f"dist_{name_suffix}.png"))
    plt.close()
    
    return geo, avg, win, df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True)
    parser.add_argument("--limit", type=int, default=1500)
    args = parser.parse_args()
    
    print(f"⚔️ MODEL TOURNAMENT: {args.iter}")
    output_dir = os.path.join(CURRENT_DIR, "test_runs", args.iter)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)
        art['scaler_mean'] = art['scaler_mean'].astype(np.float32)
        art['scaler_scale'] = art['scaler_scale'].astype(np.float32)

    reg, short_m, long_m = load_models(args.iter, art)
    
    df_feat = pd.read_csv(os.path.join(CURRENT_DIR, "data", "features_clean.csv"))
    df_man = pd.read_csv(os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv"))
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')
    
    with open(os.path.join(CURRENT_DIR, "data/splits/test_benchmarks.txt"), 'r') as f:
        test_names = {l.strip() for l in f}
    
    def resolve(p):
        if pd.isna(p): return None
        if os.path.exists(p): return p
        rel = p.replace("/app/", "").replace("polybench/", "polybench_full/")
        loc = os.path.join(os.path.join(FYP_ROOT, "compiler_space"), rel)
        return loc if os.path.exists(loc) else None
        
    df['local_path'] = df['original_path'].apply(resolve)
    valid_df = df[df['benchmark_name'].isin(test_names) & df['local_path'].notna()].drop_duplicates(subset=['benchmark_name'])
    if args.limit: valid_df = valid_df.iloc[:args.limit]
    
    poly_utils = os.path.join(FYP_ROOT, "compiler_space/polybench_full/utilities")
    source_root = os.path.join(FYP_ROOT, "compiler_space")
    
    stats_short = None; df_short = None
    stats_long = None; df_long = None
    
    if short_m:
        print(f"\n🧪 Evaluating SHORT Model...")
        g, a, w, df_short = evaluate_candidate(short_m, reg, valid_df, art, poly_utils, output_dir, "short")
        stats_short = {"geo": g, "win": w}
        print(f"   Win Rate: {w:.2f}% | Geo: {g:.4f}")
        
    if long_m:
        print(f"\n🧪 Evaluating LONG Model...")
        g, a, w, df_long = evaluate_candidate(long_m, reg, valid_df, art, poly_utils, output_dir, "long")
        stats_long = {"geo": g, "win": w}
        print(f"   Win Rate: {w:.2f}% | Geo: {g:.4f}")
        
    # Winner Logic
    winner = None
    if stats_short and stats_long:
        plt.figure(figsize=(10,6))
        sns.kdeplot(df_short['speedup'], label='Short', fill=True, alpha=0.3)
        sns.kdeplot(df_long['speedup'], label='Long', fill=True, alpha=0.3)
        plt.axvline(1.0, color='red', linestyle='--')
        plt.legend()
        plt.title("Model Comparison")
        plt.savefig(os.path.join(output_dir, "comparison.png"))
        plt.close()
        
        if stats_long['win'] >= stats_short['win']:
            winner = f"GAT2T_{args.iter}_long.pth"; print("\n✅ WINNER: LONG Model")
        else:
            winner = f"GAT2T_{args.iter}_short.pth"; print("\n✅ WINNER: SHORT Model")
    elif stats_long: winner = f"GAT2T_{args.iter}_long.pth"
    elif stats_short: winner = f"GAT2T_{args.iter}_short.pth"
        
    if winner:
        src = os.path.join(CURRENT_DIR, "saved_models", winner)
        dst = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_best.pth")
        shutil.copy(src, dst)
        print(f"   💾 Saved Champion to: {dst}")

if __name__ == "__main__":
    main()
