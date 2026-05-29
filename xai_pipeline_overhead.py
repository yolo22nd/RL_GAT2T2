"""
XAI End-to-End Pipeline Overhead Test
======================================
Measures the practical cost of the AI optimization pipeline vs plain -O3.
Times every sub-step: XGBoost prediction, model inference, IR emission, opt, compile, run.

Usage:
  python3 -m RL_GAT2T2.xai_pipeline_overhead --iter i4 --limit 1500
"""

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
from tqdm import tqdm

import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T2.final_model_v2 import CompilerPolicyV2
from RL_GAT2T2.worker_3_evaluate_v2 import (
    load_models, _build_memory_v2, _build_encoder_memory,
    get_target_prompts, _tokens_to_passes, _geomean
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_STDIN_PADDING = b"0\n" * 1000


def run_cmd_timed(cmd, timeout=3.0, stdin_data=None):
    """Run command, return (success, elapsed_seconds)."""
    s = time.time()
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, input=stdin_data, timeout=timeout)
        return True, time.time() - s
    except Exception:
        return False, time.time() - s


def time_execution(exe_path, n_runs=3):
    """Time binary execution, return (median_time, all_times) or (None, [])."""
    times = []
    for _ in range(n_runs):
        s = time.time()
        try:
            subprocess.run(exe_path, shell=True, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, input=_STDIN_PADDING, timeout=3.0)
            times.append(time.time() - s)
        except Exception:
            pass
    if times:
        return statistics.median(times), times
    return None, []


def evaluate_overhead(model, regressor, test_df, artifacts, poly_utils, output_dir, resume=True):
    """Run overhead measurement for all benchmarks."""
    vocab = artifacts['vocab']
    results = []
    checkpoint_path = os.path.join(output_dir, "checkpoint_overhead.csv")
    log_path = os.path.join(output_dir, "progress.log")

    completed_benchmarks = set()
    if resume and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        results = existing.to_dict('records')
        completed_benchmarks = set(existing['benchmark'])
        print(f"   ♻️ Resumed {len(results)} benchmarks from checkpoint")

    work_dir = os.path.expanduser(f"~/fyp_overhead_{int(time.time())}")
    os.makedirs(work_dir, exist_ok=True)
    utils_dir = os.path.join(work_dir, "utilities")
    if os.path.exists(poly_utils) and not os.path.exists(utils_dir):
        shutil.copytree(poly_utils, utils_dir)

    feat_cols = [c for c in test_df.columns if c not in [
        'benchmark_name', 'key', 'source_path', 'local_path', 'original_path'
    ]]

    inv_vocab = {v: k for k, v in vocab.items()}
    pbar = tqdm(test_df.iterrows(), total=len(test_df), desc="Overhead", unit="bench")

    try:
        for _, row in pbar:
            try:
                name = row['benchmark_name']
                if name in completed_benchmarks:
                    continue

                dest_c = os.path.join(work_dir, f"{name}.c")
                shutil.copy(row['local_path'], dest_c)
                is_polybench = "polybench" in row['local_path']
                raw_feats = row[feat_cols].values.astype(np.float32)

                flags = f"-I {utils_dir} -DPOLYBENCH_TIME {os.path.join(utils_dir, 'polybench.c')}" \
                    if is_polybench else "-lm"
                inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if is_polybench else ""
                lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" \
                    if is_polybench else "-lm"

                # === O3 PIPELINE ===
                exe_o3 = os.path.join(work_dir, f"{name}_o3")
                ok, t_compile_o3 = run_cmd_timed(f"clang -O3 {dest_c} {flags} -o {exe_o3}")
                if not ok:
                    continue
                t_run_o3, _ = time_execution(exe_o3)
                if t_run_o3 is None:
                    continue

                # === AI PIPELINE ===
                # Step 1: XGBoost prediction
                t0 = time.time()
                features_numpy = raw_feats.reshape(1, -1)
                prompts = get_target_prompts(regressor, features_numpy)
                t_xgb = time.time() - t0

                # Step 2: Model inference (greedy, best prompt)
                t0 = time.time()
                best_prompt = prompts[-1] if prompts else 1.5
                memory = _build_encoder_memory(model, row, best_prompt)
                input_token = torch.tensor([[1]], device=DEVICE)
                with torch.no_grad():
                    for _ in range(model.max_len):
                        logits = model._decode_step(input_token, memory)
                        next_token = logits.argmax(1).unsqueeze(1)
                        input_token = torch.cat([input_token, next_token], dim=1)
                        if next_token.item() == 2:
                            break
                token_ids = input_token.squeeze(0)[1:].cpu().numpy()
                seq = _tokens_to_passes(token_ids, inv_vocab)
                t_model = time.time() - t0

                if not seq:
                    continue

                # Step 3: Emit IR
                base_ir = os.path.join(work_dir, f"{name}.ll")
                ok, t_emit_ir = run_cmd_timed(
                    f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}")
                if not ok:
                    continue

                # Step 4: Optimize with predicted passes
                opt_ir = os.path.join(work_dir, f"{name}_opt.ll")
                ok, t_opt = run_cmd_timed(
                    f"opt -passes='{','.join(seq)}' {base_ir} -S -o {opt_ir}")
                if not ok:
                    continue

                # Step 5: Compile optimized IR
                exe_ai = os.path.join(work_dir, f"{name}_ai")
                ok, t_compile_ai = run_cmd_timed(f"clang {opt_ir} {lnk} -o {exe_ai}")
                if not ok:
                    continue

                # Step 6: Run custom binary
                t_run_ai, _ = time_execution(exe_ai)
                if t_run_ai is None:
                    continue

                # === TOTALS ===
                t_total_o3 = t_compile_o3 + t_run_o3
                t_total_ai = t_xgb + t_model + t_emit_ir + t_opt + t_compile_ai + t_run_ai
                t_ai_overhead = t_xgb + t_model + t_emit_ir + t_opt + t_compile_ai - t_compile_o3
                speedup = t_run_o3 / t_run_ai if t_run_ai > 0 else 0.0
                execution_saved = t_run_o3 - t_run_ai
                practical_win = execution_saved > t_ai_overhead

                result = {
                    "benchmark": name,
                    "t_compile_o3": round(t_compile_o3, 6),
                    "t_run_o3": round(t_run_o3, 6),
                    "t_total_o3": round(t_total_o3, 6),
                    "t_xgb_predict": round(t_xgb, 6),
                    "t_model_inference": round(t_model, 6),
                    "t_emit_ir": round(t_emit_ir, 6),
                    "t_opt": round(t_opt, 6),
                    "t_compile_ai": round(t_compile_ai, 6),
                    "t_run_ai": round(t_run_ai, 6),
                    "t_total_ai": round(t_total_ai, 6),
                    "t_ai_overhead": round(t_ai_overhead, 6),
                    "speedup": round(speedup, 4),
                    "execution_saved_ms": round(execution_saved * 1000, 2),
                    "overhead_ms": round(t_ai_overhead * 1000, 2),
                    "net_benefit_ms": round((execution_saved - t_ai_overhead) * 1000, 2),
                    "practical_win": practical_win,
                    "seq": ",".join(seq),
                }
                results.append(result)

                if len(results) % 25 == 0:
                    pd.DataFrame(results).to_csv(checkpoint_path, index=False)

                with open(log_path, "a") as lf:
                    wr = sum(1 for r in results if r['practical_win']) / len(results) * 100
                    lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                             f"Benchmark {len(results)}/{len(test_df)} | "
                             f"Practical Win: {wr:.1f}% | "
                             f"Last: {name} (spd={speedup:.2f}x, net={result['net_benefit_ms']:.1f}ms)\n")

                pbar.set_postfix(pwin=f"{sum(1 for r in results if r['practical_win'])/max(len(results),1)*100:.0f}%")

            except KeyboardInterrupt:
                raise
            except Exception:
                continue

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted! Saving partial results...")
        if results:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)
            print(f"   💾 Saved {len(results)} results to {checkpoint_path}")

    shutil.rmtree(work_dir, ignore_errors=True)

    if not results:
        print("No results collected.")
        return

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "overhead_results.csv"), index=False)
    pd.DataFrame(results).to_csv(checkpoint_path, index=False)

    # Summary statistics
    practical_wins = df['practical_win'].sum()
    practical_rate = practical_wins / len(df) * 100
    speedup_geo = _geomean(df['speedup'])
    speedup_win_rate = (df['speedup'] > 1.0).mean() * 100

    summary = {
        "count": len(df),
        "speedup_geomean": round(speedup_geo, 4),
        "speedup_win_rate": round(speedup_win_rate, 2),
        "practical_win_count": int(practical_wins),
        "practical_win_rate": round(practical_rate, 2),
        "median_overhead_ms": round(df['overhead_ms'].median(), 2),
        "median_execution_saved_ms": round(df['execution_saved_ms'].median(), 2),
        "median_net_benefit_ms": round(df['net_benefit_ms'].median(), 2),
        "avg_t_xgb_ms": round(df['t_xgb_predict'].mean() * 1000, 3),
        "avg_t_model_ms": round(df['t_model_inference'].mean() * 1000, 3),
        "avg_t_emit_ir_ms": round(df['t_emit_ir'].mean() * 1000, 1),
        "avg_t_opt_ms": round(df['t_opt'].mean() * 1000, 1),
        "avg_t_compile_ai_ms": round(df['t_compile_ai'].mean() * 1000, 1),
        "avg_t_compile_o3_ms": round(df['t_compile_o3'].mean() * 1000, 1),
    }
    with open(os.path.join(output_dir, "overhead_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    print(f"\n{'='*60}")
    print(f"  PIPELINE OVERHEAD RESULTS")
    print(f"{'='*60}")
    print(f"  Benchmarks:           {len(df)}")
    print(f"  Speedup Win Rate:     {speedup_win_rate:.1f}%")
    print(f"  Speedup Geomean:      {speedup_geo:.4f}x")
    print(f"  Practical Win Rate:   {practical_rate:.1f}%")
    print(f"  Median Overhead:      {summary['median_overhead_ms']:.1f} ms")
    print(f"  Median Exec Saved:    {summary['median_execution_saved_ms']:.1f} ms")
    print(f"  Median Net Benefit:   {summary['median_net_benefit_ms']:.1f} ms")
    print(f"\n  Avg Timing Breakdown:")
    print(f"    XGBoost predict:    {summary['avg_t_xgb_ms']:.3f} ms")
    print(f"    Model inference:    {summary['avg_t_model_ms']:.1f} ms")
    print(f"    Emit IR:            {summary['avg_t_emit_ir_ms']:.1f} ms")
    print(f"    opt passes:         {summary['avg_t_opt_ms']:.1f} ms")
    print(f"    Compile (AI):       {summary['avg_t_compile_ai_ms']:.1f} ms")
    print(f"    Compile (O3):       {summary['avg_t_compile_o3_ms']:.1f} ms")

    # Plot: net benefit distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.hist(df['net_benefit_ms'], bins=50, alpha=0.7, edgecolor='black')
    ax1.axvline(0, color='red', linestyle='--', label='Break-even')
    ax1.set_xlabel('Net Benefit (ms)')
    ax1.set_ylabel('Count')
    ax1.set_title(f'Net Benefit Distribution (Practical Win: {practical_rate:.1f}%)')
    ax1.legend()

    ax2 = axes[1]
    ax2.scatter(df['t_run_o3'] * 1000, df['net_benefit_ms'], alpha=0.3, s=10)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel('O3 Execution Time (ms)')
    ax2.set_ylabel('Net Benefit (ms)')
    ax2.set_title('Net Benefit vs Program Size')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "overhead_analysis.png"), dpi=150)
    plt.close()
    print(f"\n  Plot saved to {output_dir}/overhead_analysis.png")


def main():
    parser = argparse.ArgumentParser(description="Pipeline Overhead Test")
    parser.add_argument("--iter", required=True)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--no-resume", action="store_true", help="Start fresh")
    args = parser.parse_args()

    output_dir = os.path.join(CURRENT_DIR, "test_runs", f"{args.iter}_overhead")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    reg, models = load_models(args.iter, art)
    if "50" not in models:
        print("❌ Model epoch 50 not found")
        return
    model = models["50"]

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

    print(f"⏱️ PIPELINE OVERHEAD TEST: {args.iter} | {len(valid_df)} benchmarks")
    evaluate_overhead(model, reg, valid_df, art, poly_utils, output_dir,
                      resume=not args.no_resume)


if __name__ == "__main__":
    main()
