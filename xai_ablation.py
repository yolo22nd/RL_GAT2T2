"""
XAI Feature Ablation Study
===========================
Quantifies the importance of each input modality (GNN, Semantic, Static, Reward)
by zeroing out one memory token at a time and measuring the impact on win rate.

Usage:
  # Single condition (for parallel launch):
  python3 -m RL_GAT2T2.xai_ablation --iter i4 --limit 1500 --condition no_gnn

  # All conditions sequentially:
  python3 -m RL_GAT2T2.xai_ablation --iter i4 --limit 1500

  # Summarize after all conditions complete:
  python3 -m RL_GAT2T2.xai_ablation --iter i4 --summarize-only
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

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T2.final_model_v2 import CompilerPolicyV2
from RL_GAT2T2.worker_3_evaluate_v2 import (
    load_models, _build_memory_v2, get_target_prompts,
    _tokens_to_passes, run_cmd, _geomean
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_STDIN_PADDING = b"0\n" * 1000

ALL_CONDITIONS = ["baseline", "no_gnn", "no_sem", "no_stat", "no_reward"]


def _build_encoder_memory_ablated(model, feat_row, target_val, ablate=None):
    """Like _build_encoder_memory but zeros out one memory token."""
    gnn, sem, stat = _build_memory_v2(model, feat_row)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    tok_gnn = model.proj_gnn(gnn).unsqueeze(1)
    tok_sem = model.proj_sem(sem).unsqueeze(1)
    tok_stat = model.proj_stat(stat).unsqueeze(1)
    tok_rew = model.proj_reward(t_tgt).unsqueeze(1)

    if ablate == "no_gnn":    tok_gnn = torch.zeros_like(tok_gnn)
    elif ablate == "no_sem":  tok_sem = torch.zeros_like(tok_sem)
    elif ablate == "no_stat": tok_stat = torch.zeros_like(tok_stat)
    elif ablate == "no_reward": tok_rew = torch.zeros_like(tok_rew)

    return torch.cat([tok_gnn, tok_sem, tok_stat, tok_rew], dim=1)


def get_ablated_candidates(model, feat_row, regressor, features_numpy, vocab, ablate=None,
                           decode_mode="all", beam_width=5, temperature=0.8,
                           top_k=10, num_samples=3):
    """Generate candidate sequences under ablation using all decoding strategies.
    Builds ablated memory once per prompt, then passes it to greedy/beam/sample."""
    prompts = get_target_prompts(regressor, features_numpy)
    inv_vocab = {v: k for k, v in vocab.items()}
    seen = set()
    candidates = []

    for p in prompts:
        memory = _build_encoder_memory_ablated(model, feat_row, p, ablate=ablate)

        with torch.no_grad():
            seqs = []

            # Greedy
            if decode_mode in ("greedy", "all"):
                input_token = torch.tensor([[1]], device=DEVICE)
                for _ in range(model.max_len):
                    logits = model._decode_step(input_token, memory)
                    next_token = logits.argmax(1).unsqueeze(1)
                    input_token = torch.cat([input_token, next_token], dim=1)
                    if next_token.item() == 2:
                        break
                seq = _tokens_to_passes(input_token.squeeze(0)[1:].cpu().numpy(), inv_vocab)
                if seq:
                    seqs.append(seq)

            # Beam search (model.generate_beam takes memory directly)
            if decode_mode in ("beam", "all"):
                beam_results = model.generate_beam(memory, beam_width=beam_width)
                for ids, _ in beam_results:
                    seq = _tokens_to_passes(ids, inv_vocab)
                    if seq:
                        seqs.append(seq)

            # Temperature sampling (model.generate_sample takes memory directly)
            if decode_mode in ("sample", "all"):
                sample_results = model.generate_sample(
                    memory, temperature=temperature, top_k=top_k, num_samples=num_samples)
                for ids, _ in sample_results:
                    seq = _tokens_to_passes(ids, inv_vocab)
                    if seq:
                        seqs.append(seq)

        for seq in seqs:
            key = tuple(seq)
            if key not in seen:
                seen.add(key)
                candidates.append(seq)

    return candidates


def run_condition(condition, model_key, model, regressor, test_df, artifacts,
                  poly_utils, output_dir, resume=True, decode_mode="all",
                  beam_width=5, temperature=0.8, top_k=10, num_samples=3):
    """Run a single ablation condition over all benchmarks."""
    ablate = None if condition == "baseline" else condition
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

    work_dir = os.path.expanduser(f"~/fyp_ablation_{condition}_{int(time.time())}")
    os.makedirs(work_dir, exist_ok=True)
    utils_dir = os.path.join(work_dir, "utilities")
    if os.path.exists(poly_utils) and not os.path.exists(utils_dir):
        shutil.copytree(poly_utils, utils_dir)

    feat_cols = [c for c in test_df.columns if c not in [
        'benchmark_name', 'key', 'source_path', 'local_path', 'original_path'
    ]]

    log_sum = sum(np.log(r['speedup']) for r in results) if results else 0.0
    win_count = sum(1 for r in results if r['speedup'] > 1.0)

    pbar = tqdm(test_df.iterrows(), total=len(test_df), desc=f"[{condition}]", unit="bench")
    try:
        for _, row in pbar:
            try:
                name = row['benchmark_name']
                if name in completed_benchmarks:
                    continue
                dest_c = os.path.join(work_dir, f"{name}.c")
                shutil.copy(row['local_path'], dest_c)

                raw_feats = row[feat_cols].values.astype(np.float32)
                is_polybench = "polybench" in row['local_path']

                exe_o3 = os.path.join(work_dir, f"{name}_o3")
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

                candidates = get_ablated_candidates(
                    model, row, regressor, raw_feats.reshape(1, -1), vocab, ablate=ablate,
                    decode_mode=decode_mode, beam_width=beam_width,
                    temperature=temperature, top_k=top_k, num_samples=num_samples
                )

                best_spd, best_seq = 0.0, ""
                base_ir = os.path.join(work_dir, f"{name}.ll")
                inc = f"-I {utils_dir} -DPOLYBENCH_TIME" if is_polybench else ""
                lnk = f"-I {utils_dir} {os.path.join(utils_dir, 'polybench.c')}" \
                    if is_polybench else "-lm"

                if not run_cmd(f"clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone {inc} {dest_c} -o {base_ir}"):
                    continue

                for seq in candidates:
                    opt_ir = os.path.join(work_dir, f"{name}_opt.ll")
                    exe_ai = os.path.join(work_dir, f"{name}_ai")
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
                    result = {"benchmark": name, "speedup": best_spd,
                              "seq": best_seq, "n_candidates": len(candidates)}
                    results.append(result)
                    log_sum += np.log(best_spd)
                    win_count += (best_spd > 1.0)
                    if len(results) % 25 == 0:
                        pd.DataFrame(results).to_csv(checkpoint_path, index=False)
                    with open(log_path, "a") as lf:
                        geo_so_far = np.exp(log_sum / len(results))
                        wr = win_count / len(results) * 100
                        lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                                 f"Benchmark {len(results)}/{len(test_df)} | "
                                 f"Win Rate: {wr:.1f}% | Geo: {geo_so_far:.3f} | "
                                 f"Last: {name} ({best_spd:.2f}x)\n")

                pbar.set_postfix(win=f"{win_count/max(len(results),1)*100:.0f}%")
            except KeyboardInterrupt:
                raise
            except Exception:
                continue
    except KeyboardInterrupt:
        print(f"\n⚠️ [{condition}] Interrupted! Saving partial results...")
        if results:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)
            print(f"   💾 Saved {len(results)} results to {checkpoint_path}")

    shutil.rmtree(work_dir, ignore_errors=True)

    if not results:
        return {"condition": condition, "count": 0, "win_rate": 0.0, "geomean": 0.0}

    df = pd.DataFrame(results)
    geo = _geomean(df['speedup'])
    win = (df['speedup'] > 1.0).mean() * 100

    # Save final results
    df.to_csv(os.path.join(output_dir, f"results_{model_key}.csv"), index=False)
    pd.DataFrame(results).to_csv(checkpoint_path, index=False)

    summary = {"condition": condition, "count": len(df), "win_rate": round(win, 2),
               "geomean": round(geo, 4)}
    with open(os.path.join(output_dir, f"summary_{model_key}.json"), "w") as f:
        json.dump(summary, f, indent=4)

    print(f"   [{condition}] Done: {len(df)} benchmarks | Win: {win:.1f}% | Geo: {geo:.4f}")
    return summary


def generate_summary(iter_tag):
    """Read all condition summaries and produce ablation_summary.json."""
    base_dir = os.path.join(CURRENT_DIR, "test_runs")
    summaries = {}
    baseline_wr = None

    for cond in ALL_CONDITIONS:
        cond_dir = os.path.join(base_dir, f"{iter_tag}_ablation_{cond}")
        summary_path = os.path.join(cond_dir, "summary_50.json")
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                s = json.load(f)
            summaries[cond] = s
            if cond == "baseline":
                baseline_wr = s["win_rate"]

    if baseline_wr is not None:
        for cond in summaries:
            if cond != "baseline":
                summaries[cond]["delta_wr"] = round(summaries[cond]["win_rate"] - baseline_wr, 2)
                summaries[cond]["delta_geo"] = round(
                    summaries[cond]["geomean"] - summaries["baseline"]["geomean"], 4)

    out_dir = os.path.join(base_dir, f"{iter_tag}_ablation")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ablation_summary.json")
    with open(out_path, "w") as f:
        json.dump(summaries, f, indent=4)
    print(f"📊 Ablation summary saved to {out_path}")
    for cond, s in summaries.items():
        delta = f" (Δ {s.get('delta_wr', 'N/A')}%)" if cond != "baseline" else ""
        print(f"   {cond:12s}: Win {s['win_rate']:.1f}% | Geo {s['geomean']:.4f}{delta}")
    return summaries


def main():
    parser = argparse.ArgumentParser(description="XAI Feature Ablation Study")
    parser.add_argument("--iter", required=True)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--condition", choices=ALL_CONDITIONS, default=None,
                        help="Run a single condition (for parallel launch). Default: run all.")
    parser.add_argument("--decode-mode", choices=["greedy", "beam", "sample", "all"], default="all",
                        help="Decoding strategy (default: all, matching main eval)")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true", help="Start fresh")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Just generate summary from existing results")
    args = parser.parse_args()

    if args.summarize_only:
        generate_summary(args.iter)
        return

    conditions = [args.condition] if args.condition else ALL_CONDITIONS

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

    print(f"🧬 ABLATION STUDY: {args.iter} | {len(valid_df)} benchmarks | Conditions: {conditions}")

    for cond in conditions:
        output_dir = os.path.join(CURRENT_DIR, "test_runs", f"{args.iter}_ablation_{cond}")
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"  Running condition: {cond}")
        print(f"{'='*60}")
        run_condition(cond, "50", model, reg, valid_df, art, poly_utils, output_dir,
                      resume=not args.no_resume, decode_mode=args.decode_mode,
                      beam_width=args.beam_width, temperature=args.temperature,
                      top_k=args.top_k, num_samples=args.num_samples)

    if len(conditions) == len(ALL_CONDITIONS):
        generate_summary(args.iter)


if __name__ == "__main__":
    main()
