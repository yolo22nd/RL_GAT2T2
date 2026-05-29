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
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from RL_GAT2T2.final_model_v2 import CompilerPolicyV2
import data_utils

WORK_DIR = os.path.expanduser(f"~/fyp_eval_v2_{int(time.time())}")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_STDIN_PADDING = b"0\n" * 1000  # pre-allocated for benchmarks that read stdin

# ================= HELPERS =================
def load_models(iter_tag, artifacts):
    # 1. XGBoost
    xgb_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_xgb.json")
    regressor = None
    if os.path.exists(xgb_path):
        regressor = xgb.Booster()
        regressor.load_model(xgb_path)
    else:
        print(f"⚠️ Regressor missing: {xgb_path}")

    # 2. Policy Loader
    def load_policy(suffix):
        path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_{suffix}.pth")
        if not os.path.exists(path):
            return None
        model = CompilerPolicyV2(
            vocab_size=len(artifacts['vocab']),
            hidden_dim=256,
            dec_layers=4,
            heads=8,
            dropout=0.0
        ).to(DEVICE)
        try:
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.eval()
            return model
        except Exception:
            return None

    # Load ALL Epoch-Based Candidates
    models = {
        "50": load_policy("50"),
        "100": load_policy("100"),
        "300": load_policy("300"),
        "600": load_policy("600"),
        "1300": load_policy("1300"),
        "1600": load_policy("1600"),
        "2000": load_policy("2000"),

    }

    return regressor, {k: v for k, v in models.items() if v is not None}

def get_target_prompts(regressor, features_numpy):
    prompts = [1.2, 1.5]

    if regressor is not None:
        dmatrix = xgb.DMatrix(features_numpy)
        pred_log = regressor.predict(dmatrix)[0]
        pred_speedup = np.exp(pred_log)
        prompts.append(max(1.01, min(5.0, pred_speedup)))
        prompts.append(max(1.01, min(5.0, pred_speedup * 1.2)))

    return sorted(list(set(prompts)))

def _build_memory_v2(model, feat_row):
    """Build feature tensors from a pandas row for the V2 multi-token model."""
    gnn = torch.tensor(feat_row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    sem = torch.tensor(feat_row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    exclude = list(feat_row.filter(like='gnn_').index) + list(feat_row.filter(like='embed_').index) + \
              ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
    stat = torch.tensor(feat_row.drop(exclude, errors='ignore').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    return gnn, sem, stat

def _build_encoder_memory(model, feat_row, target_val):
    """Run feature projectors to build the [1, 4, H] memory tensor."""
    gnn, sem, stat = _build_memory_v2(model, feat_row)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    tok_gnn = model.proj_gnn(gnn).unsqueeze(1)
    tok_sem = model.proj_sem(sem).unsqueeze(1)
    tok_stat = model.proj_stat(stat).unsqueeze(1)
    tok_rew = model.proj_reward(t_tgt).unsqueeze(1)
    return torch.cat([tok_gnn, tok_sem, tok_stat, tok_rew], dim=1)  # [1, 4, H]

def _tokens_to_passes(token_ids, inv_vocab):
    """Convert token IDs to a list of LLVM pass names."""
    seq = []
    for tid in token_ids:
        t = int(tid.item()) if hasattr(tid, 'item') else int(tid)
        w = inv_vocab.get(t, "")
        if w in ["<SOS>", "<PAD>", "<EOS>"]:
            continue
        seq.append(w.lstrip('-'))
    return seq

def predict_sequence(model, feat_row, target_val, vocab):
    """Original greedy decoding — returns a single pass list."""
    gnn, sem, stat = _build_memory_v2(model, feat_row)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        out = model(gnn, sem, stat, t_tgt)
        if out.dim() == 3:
            out = out.argmax(dim=-1)
        token_ids = out.squeeze().cpu().numpy()

    if token_ids.ndim == 0:
        token_ids = np.array([token_ids])

    inv_vocab = {v: k for k, v in vocab.items()}
    return _tokens_to_passes(token_ids, inv_vocab)

def predict_sequences_beam(model, feat_row, target_val, vocab, beam_width=5):
    """Beam search — returns list of pass-name lists."""
    inv_vocab = {v: k for k, v in vocab.items()}
    with torch.no_grad():
        memory = _build_encoder_memory(model, feat_row, target_val)
        results = model.generate_beam(memory, beam_width=beam_width)
    return [_tokens_to_passes(ids, inv_vocab) for ids, _ in results]

def predict_sequences_sample(model, feat_row, target_val, vocab, temperature=0.8, top_k=10, num_samples=3):
    """Temperature sampling — returns list of pass-name lists."""
    inv_vocab = {v: k for k, v in vocab.items()}
    with torch.no_grad():
        memory = _build_encoder_memory(model, feat_row, target_val)
        results = model.generate_sample(memory, temperature=temperature, top_k=top_k, num_samples=num_samples)
    return [_tokens_to_passes(ids, inv_vocab) for ids, _ in results]

def get_all_candidates(model, feat_row, regressor, features_numpy, vocab,
                       decode_mode="all", beam_width=5, temperature=0.8, top_k=10, num_samples=3):
    """Generate all unique candidate pass sequences for a single benchmark."""
    prompts = get_target_prompts(regressor, features_numpy)
    seen = set()
    candidates = []

    for p in prompts:
        seqs = []
        if decode_mode in ("greedy", "all"):
            s = predict_sequence(model, feat_row, p, vocab)
            if s: seqs.append(s)
        if decode_mode in ("beam", "all"):
            seqs.extend(predict_sequences_beam(model, feat_row, p, vocab, beam_width=beam_width))
        if decode_mode in ("sample", "all"):
            seqs.extend(predict_sequences_sample(model, feat_row, p, vocab,
                        temperature=temperature, top_k=top_k, num_samples=num_samples))
        for seq in seqs:
            if not seq: continue
            key = tuple(seq)
            if key not in seen:
                seen.add(key)
                candidates.append(seq)
    return candidates

def _geomean(speedups):
    arr = np.asarray(speedups, dtype=float)
    return float(np.exp(np.log(arr).mean())) if len(arr) > 0 else 0.0

def run_cmd(cmd, timeout=3.0, stdin_data=None):
    try:
        subprocess.run(
            cmd, shell=True, check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            input=stdin_data,
            timeout=timeout
        )
        return True
    except Exception:
        return False

def _compile_and_measure(name, local_path, candidates, work_dir, utils_dir):
    """Worker function: compile O3 baseline + all candidates, measure timing.
    Runs in a subprocess via ProcessPoolExecutor. Uses per-benchmark subdirectory."""
    bench_dir = os.path.join(work_dir, f"{name}_{os.getpid()}")
    os.makedirs(bench_dir, exist_ok=True)
    # Copy polybench utilities if needed
    local_utils = os.path.join(bench_dir, "utilities")
    if os.path.exists(utils_dir) and not os.path.exists(local_utils):
        shutil.copytree(utils_dir, local_utils)

    stdin_data = b"0\n" * 1000
    is_poly = "polybench" in local_path

    try:
        dest_c = os.path.join(bench_dir, f"{name}.c")
        shutil.copy(local_path, dest_c)

        # O3 baseline
        exe_o3 = os.path.join(bench_dir, f"{name}_o3")
        flags = f"-I {local_utils} -DPOLYBENCH_TIME {os.path.join(local_utils, 'polybench.c')}" \
            if is_poly else "-lm"
        if not run_cmd(f"clang -O3 {dest_c} {flags} -o {exe_o3}"):
            return None

        t_o3s = []
        for _ in range(3):
            s = time.time()
            if run_cmd(exe_o3, stdin_data=stdin_data):
                t_o3s.append(time.time() - s)
        if not t_o3s:
            return None
        t_o3 = statistics.median(t_o3s)

        # Emit IR
        base_ir = os.path.join(bench_dir, f"{name}.ll")
        inc = f"-I {local_utils} -DPOLYBENCH_TIME" if is_poly else ""
        lnk = f"-I {local_utils} {os.path.join(local_utils, 'polybench.c')}" if is_poly else "-lm"
        if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"):
            return None

        best_spd, best_seq = 0.0, ""
        for seq in candidates:
            opt_ir = os.path.join(bench_dir, f"{name}_opt.ll")
            exe_ai = os.path.join(bench_dir, f"{name}_ai")
            if not run_cmd(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"):
                continue
            if not run_cmd(f"clang {opt_ir} {lnk} -o {exe_ai}"):
                continue
            t_ais = []
            for _ in range(3):
                s = time.time()
                if run_cmd(exe_ai, stdin_data=stdin_data):
                    t_ais.append(time.time() - s)
            if not t_ais:
                continue
            spd = t_o3 / statistics.median(t_ais)
            if spd > best_spd:
                best_spd, best_seq = spd, ",".join(seq)

        if best_spd > 0:
            return {"benchmark": name, "speedup": best_spd, "seq": best_seq, "n_candidates": len(candidates)}
        return None
    except Exception:
        return None
    finally:
        shutil.rmtree(bench_dir, ignore_errors=True)


def evaluate_candidate(model_key, model, regressor, test_df, artifacts, poly_utils, output_dir,
                        decode_mode="greedy", beam_width=5, temperature=0.8, top_k=10, num_samples=3,
                        resume=True, workers=1):
    print(f"🧪 Evaluating Candidate: {model_key} [decode={decode_mode}]")
    vocab = artifacts['vocab']
    results = []
    checkpoint_path = os.path.join(output_dir, f"checkpoint_{model_key}.csv")
    log_path = os.path.join(output_dir, "progress.log")

    completed_benchmarks = set()
    if resume and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        results = existing.to_dict('records')
        completed_benchmarks = set(existing['benchmark'])
        print(f"   ♻️ Resumed {len(results)} benchmarks from checkpoint")

    if not os.path.exists(WORK_DIR):
        os.makedirs(WORK_DIR)
    utils_dir = os.path.join(WORK_DIR, "utilities")
    if os.path.exists(poly_utils) and not os.path.exists(utils_dir):
        shutil.copytree(poly_utils, utils_dir)

    feat_cols = [c for c in test_df.columns if c not in [
        'benchmark_name', 'key', 'source_path', 'local_path', 'original_path'
    ]]

    total_candidates = 0
    # Running accumulators for O(1) progress stats instead of O(N) rescans
    log_sum = sum(np.log(r['speedup']) for r in results) if results else 0.0
    win_count = sum(1 for r in results if r['speedup'] > 1.0)

    def _record_result(result, name):
        """Append result and update accumulators, checkpoint, and progress log."""
        nonlocal log_sum, win_count, total_candidates
        results.append(result)
        log_sum += np.log(result['speedup'])
        win_count += (result['speedup'] > 1.0)
        total_candidates += result['n_candidates']
        if len(results) % 25 == 0:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)
        with open(log_path, "a") as lf:
            geo_so_far = np.exp(log_sum / len(results))
            wr = win_count / len(results) * 100
            lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Benchmark {len(results)}/{len(test_df)} | "
                     f"Win Rate: {wr:.1f}% | Geo: {geo_so_far:.3f} | Last: {name} ({result['speedup']:.2f}x)\n")

    if workers > 1:
        # === PARALLEL PATH ===
        # Phase A: Generate candidates sequentially (model inference, fast ~0.01s each)
        print(f"   ⚡ Parallel mode: {workers} workers")
        print(f"   Phase A: Generating candidates...")
        benchmark_tasks = []
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Generating", unit="bench"):
            name = row['benchmark_name']
            if name in completed_benchmarks:
                continue
            try:
                raw_feats = row[feat_cols].values.astype(np.float32)
                candidates = get_all_candidates(
                    model, row, regressor, raw_feats.reshape(1, -1), vocab,
                    decode_mode=decode_mode, beam_width=beam_width,
                    temperature=temperature, top_k=top_k, num_samples=num_samples
                )
                if candidates:
                    benchmark_tasks.append((name, row['local_path'], candidates))
            except Exception:
                continue

        print(f"   Phase B: Compiling & timing {len(benchmark_tasks)} benchmarks with {workers} workers...")
        pbar = tqdm(total=len(benchmark_tasks), desc="Evaluating", unit="bench")
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_compile_and_measure, name, lpath, cands, WORK_DIR, utils_dir): name
                    for name, lpath, cands in benchmark_tasks
                }
                for future in as_completed(futures):
                    bname = futures[future]
                    try:
                        result = future.result()
                        if result and result['speedup'] > 0:
                            _record_result(result, bname)
                    except Exception:
                        pass
                    pbar.set_postfix(win=f"{win_count/max(len(results),1)*100:.0f}%")
                    pbar.update(1)
        except KeyboardInterrupt:
            print("\n⚠️ Interrupted! Saving partial results...")
            if results:
                pd.DataFrame(results).to_csv(checkpoint_path, index=False)
                print(f"   💾 Saved {len(results)} results to {checkpoint_path}")
        finally:
            pbar.close()

    else:
        # === SEQUENTIAL PATH (original) ===
        pbar = tqdm(test_df.iterrows(), total=len(test_df), unit="bench")
        try:
            for _, row in pbar:
                candidates = []
                try:
                    name = row['benchmark_name']
                    if name in completed_benchmarks:
                        continue
                    dest_c = os.path.join(WORK_DIR, f"{name}.c")
                    shutil.copy(row['local_path'], dest_c)

                    raw_feats = row[feat_cols].values.astype(np.float32)
                    is_polybench = "polybench" in row['local_path']

                    exe_o3 = os.path.join(WORK_DIR, f"{name}_o3")
                    flags = f"-I {utils_dir} -DPOLYBENCH_TIME {os.path.join(utils_dir, 'polybench.c')}" \
                        if is_polybench else "-lm"
                    if not run_cmd(f"clang -O3 {dest_c} {flags} -o {exe_o3}"):
                        continue

                    t_o3s = []
                    for _ in range(3):
                        s = time.time()
                        if run_cmd(exe_o3, stdin_data=_STDIN_PADDING):
                            t_o3s.append(time.time() - s)
                    if not t_o3s:
                        continue
                    t_o3 = statistics.median(t_o3s)

                    candidates = get_all_candidates(
                        model, row, regressor, raw_feats.reshape(1, -1), vocab,
                        decode_mode=decode_mode, beam_width=beam_width,
                        temperature=temperature, top_k=top_k, num_samples=num_samples
                    )

                    best_spd, best_seq = 0.0, ""
                    base_ir = os.path.join(WORK_DIR, f"{name}.ll")
                    inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if is_polybench else ""
                    lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" \
                        if is_polybench else "-lm"

                    if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"):
                        continue

                    for seq in candidates:
                        opt_ir = os.path.join(WORK_DIR, f"{name}_opt.ll")
                        exe_ai = os.path.join(WORK_DIR, f"{name}_ai")
                        if not run_cmd(f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}"):
                            continue
                        if not run_cmd(f"clang {opt_ir} {lnk} -o {exe_ai}"):
                            continue
                        t_ais = []
                        for _ in range(3):
                            s = time.time()
                            if run_cmd(exe_ai, stdin_data=_STDIN_PADDING):
                                t_ais.append(time.time() - s)
                        if not t_ais:
                            continue
                        spd = t_o3 / statistics.median(t_ais)
                        if spd > best_spd:
                            best_spd, best_seq = spd, ",".join(seq)

                    if best_spd > 0:
                        _record_result({"benchmark": name, "speedup": best_spd, "seq": best_seq,
                                        "n_candidates": len(candidates)}, name)
                    pbar.set_postfix(win=f"{win_count/max(len(results),1)*100:.0f}%",
                                    cands=len(candidates))
                except KeyboardInterrupt:
                    raise
                except Exception:
                    continue
        except KeyboardInterrupt:
            print("\n⚠️ Interrupted! Saving partial results...")
            if results:
                pd.DataFrame(results).to_csv(checkpoint_path, index=False)
                print(f"   💾 Saved {len(results)} results to {checkpoint_path}")

    shutil.rmtree(WORK_DIR, ignore_errors=True)

    if not results:
        return 0.0, 0.0, pd.DataFrame()

    df = pd.DataFrame(results)
    geo = _geomean(df['speedup'])
    win = (df['speedup'] > 1.0).mean() * 100
    avg = df['speedup'].mean()
    avg_cands = total_candidates / max(len(test_df), 1)

    df.to_csv(os.path.join(output_dir, f"results_{model_key}.csv"), index=False)
    with open(os.path.join(output_dir, f"summary_{model_key}.json"), "w") as f:
        json.dump({
            "model": model_key, "count": len(df), "geomean": geo, "average": avg,
            "win_rate": win, "decode_mode": decode_mode, "beam_width": beam_width,
            "temperature": temperature, "num_samples": num_samples,
            "avg_candidates_per_bench": round(avg_cands, 1)
        }, f, indent=4)

    print(f"   Win: {win:.2f}% | Geo: {geo:.4f} | Avg Candidates: {avg_cands:.1f}")
    return geo, win, df

# ================= MAIN =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--decode-mode", choices=["greedy", "beam", "sample", "all"], default="greedy",
                        help="Decoding strategy: greedy (original), beam, sample, or all combined")
    parser.add_argument("--beam-width", type=int, default=5, help="Beam width for beam search")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature for sampling")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k filtering for sampling")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of samples per prompt")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh, ignoring any checkpoint")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (1=sequential, 6-8 recommended)")
    args = parser.parse_args()

    suffix = f"{args.iter}_v2" if args.decode_mode == "greedy" else f"{args.iter}_{args.decode_mode}"
    print(f"⚔️ MODEL TOURNAMENT V2: {args.iter} [decode={args.decode_mode}]")
    output_dir = os.path.join(CURRENT_DIR, "test_runs", suffix)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    reg, models = load_models(args.iter, art)

    df_feat = pd.read_csv(os.path.join(CURRENT_DIR, "data", "features_clean.csv"))
    df_man = pd.read_csv(os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv"))
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')

    with open(os.path.join(CURRENT_DIR, "data/splits/test_benchmarks.txt")) as f:
        test_names = {l.strip() for l in f}

    def resolve(p):
        if pd.isna(p):
            return None
        if os.path.exists(p):
            return p
        rel = p.replace("/app/", "")
        loc = os.path.join(FYP_ROOT, "compiler_space", rel)
        return loc if os.path.exists(loc) else None

    df['local_path'] = df['original_path'].apply(resolve)
    valid_df = df[df['benchmark_name'].isin(test_names) & df['local_path'].notna()] \
        .drop_duplicates(subset=['benchmark_name'])
    if args.limit:
        valid_df = valid_df.iloc[:args.limit]

    poly_utils = os.path.join(FYP_ROOT, "compiler_space/polybench/utilities")

    scores, dfs = {}, {}
    for key, model in models.items():
        geo, win, df_res = evaluate_candidate(
            key, model, reg, valid_df, art, poly_utils, output_dir,
            decode_mode=args.decode_mode, beam_width=args.beam_width,
            temperature=args.temperature, top_k=args.top_k, num_samples=args.num_samples,
            resume=not args.no_resume, workers=args.workers
        )
        scores[key] = win
        dfs[key] = df_res

    plt.figure(figsize=(10, 6))
    for key, df_ in dfs.items():
        if not df_.empty:
            sns.kdeplot(df_['speedup'], label=f"{key} ({scores[key]:.1f}%)", fill=True, alpha=0.3)
    plt.axvline(1.0, color='red', linestyle='--')
    plt.legend()
    plt.title(f"Model Comparison: {args.iter} [{args.decode_mode}]")
    plt.savefig(os.path.join(output_dir, "comparison.png"))
    plt.close()

    if scores:
        winner_key = max(scores, key=scores.get)
        print(f"\n🏆 CHAMPION: {winner_key} Model ({scores[winner_key]:.2f}%)")
        src = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_{winner_key}.pth")
        dst = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{args.iter}_best.pth")
        shutil.copy(src, dst)
        print(f"   💾 Saved Champion to: {dst}")

if __name__ == "__main__":
    main()
