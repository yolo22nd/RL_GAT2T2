"""
XAI Visualization Suite for CompilerPolicyV2
=============================================
Produces thesis-ready explainability artifacts:

1. Cross-Attention Heatmaps — which memory tokens (GNN/Semantic/Static/Reward)
   the decoder attends to when generating each pass
2. SHAP Feature Importance — what drives the XGBoost target speedup predictions
3. Pass Sequence Pattern Analysis — from existing evaluation results

Usage:
    python3 -m RL_GAT2T2.xai_visualize --iter i4 --limit 100
    python3 -m RL_GAT2T2.xai_visualize --iter i4 --limit 100 --only attention
    python3 -m RL_GAT2T2.xai_visualize --iter i4 --only shap
    python3 -m RL_GAT2T2.xai_visualize --iter i4 --only patterns
"""

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
import sys
import json
import pickle
import argparse
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter, defaultdict

plt.switch_backend('Agg')

# ================= PATHS =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)
sys.path.append(RL_DIR)

from RL_GAT2T2.final_model_v2 import CompilerPolicyV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEMORY_TOKEN_NAMES = ["GNN\n(256d graph)", "Semantic\n(100d embed)", "Static\n(18d compiler)", "Reward\n(1d target)"]
MEMORY_TOKEN_SHORT = ["GNN", "Semantic", "Static", "Reward"]


# ================= DATA LOADING (reused from worker) =================
def load_data(iter_tag, limit=None):
    """Load model, regressor, features, vocab — same as worker_3_evaluate_v2."""
    with open(os.path.join(CURRENT_DIR, "saved_models", "i0_artifacts.pkl"), "rb") as f:
        artifacts = pickle.load(f)
    vocab = artifacts['vocab']

    # XGBoost
    xgb_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_xgb.json")
    regressor = None
    if os.path.exists(xgb_path):
        regressor = xgb.Booster()
        regressor.load_model(xgb_path)

    # Policy model
    model = CompilerPolicyV2(
        vocab_size=len(vocab), hidden_dim=256, dec_layers=4, heads=8, dropout=0.0
    ).to(DEVICE)
    ckpt_path = os.path.join(CURRENT_DIR, "saved_models", f"GAT2T_{iter_tag}_50.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    # Features
    df_feat = pd.read_csv(os.path.join(CURRENT_DIR, "data", "features_clean.csv"))
    df_man = pd.read_csv(os.path.join(FYP_ROOT, "dataset_14k_prep", "clean_manifest.csv"))
    df = df_feat.merge(df_man[['benchmark_name', 'original_path']], on='benchmark_name', how='left')

    with open(os.path.join(CURRENT_DIR, "data/splits/test_benchmarks.txt")) as f:
        test_names = {l.strip() for l in f}

    valid_df = df[df['benchmark_name'].isin(test_names)].drop_duplicates(subset=['benchmark_name'])
    if limit:
        valid_df = valid_df.iloc[:limit]

    return model, regressor, valid_df, vocab, artifacts


def _build_memory_v2(model, feat_row):
    gnn = torch.tensor(feat_row.filter(like='gnn_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    sem = torch.tensor(feat_row.filter(like='embed_').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    exclude = list(feat_row.filter(like='gnn_').index) + list(feat_row.filter(like='embed_').index) + \
              ['benchmark_name', 'key', 'source_path', 'local_path', 'original_path']
    stat = torch.tensor(feat_row.drop(exclude, errors='ignore').values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    return gnn, sem, stat


def _build_encoder_memory(model, feat_row, target_val):
    gnn, sem, stat = _build_memory_v2(model, feat_row)
    t_tgt = torch.tensor([[target_val]], dtype=torch.float32).to(DEVICE)
    tok_gnn = model.proj_gnn(gnn).unsqueeze(1)
    tok_sem = model.proj_sem(sem).unsqueeze(1)
    tok_stat = model.proj_stat(stat).unsqueeze(1)
    tok_rew = model.proj_reward(t_tgt).unsqueeze(1)
    return torch.cat([tok_gnn, tok_sem, tok_stat, tok_rew], dim=1)


def get_target_prompts(regressor, features_numpy):
    prompts = [1.2, 1.5]
    if regressor is not None:
        dmatrix = xgb.DMatrix(features_numpy)
        pred_log = regressor.predict(dmatrix)[0]
        pred_speedup = np.exp(pred_log)
        prompts.append(max(1.01, min(5.0, pred_speedup)))
        prompts.append(max(1.01, min(5.0, pred_speedup * 1.2)))
    return sorted(list(set(prompts)))


def _tokens_to_passes(token_ids, inv_vocab):
    seq = []
    for tid in token_ids:
        t = int(tid.item()) if hasattr(tid, 'item') else int(tid)
        w = inv_vocab.get(t, "")
        if w in ["<SOS>", "<PAD>", "<EOS>"]:
            continue
        seq.append(w.lstrip('-'))
    return seq


# =====================================================================
# PART 1: CROSS-ATTENTION EXTRACTION
# =====================================================================
class AttentionCapture:
    """Monkey-patches TransformerDecoderLayer._mha_block to force need_weights=True
    and captures the cross-attention weights per layer per decode step."""

    def __init__(self, model):
        self.model = model
        self.cross_attn_weights = {}  # layer_idx -> list of [1, tgt_len, 4] tensors
        self._originals = {}  # layer_idx -> original _mha_block method

    def install(self):
        """Replace _mha_block on each decoder layer to capture attention weights."""
        for layer_idx, layer in enumerate(self.model.transformer_decoder.layers):
            self.cross_attn_weights[layer_idx] = []
            original = layer._mha_block
            self._originals[layer_idx] = original
            layer._mha_block = self._make_patched_mha(layer_idx, layer)

    def _make_patched_mha(self, layer_idx, layer):
        capture = self
        def patched_mha_block(x, mem, attn_mask=None, key_padding_mask=None, is_causal=False):
            # Call multihead_attn with need_weights=True
            attn_out, attn_weights = layer.multihead_attn(
                x, mem, mem,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                is_causal=is_causal,
                need_weights=True,
                average_attn_weights=True,  # average over heads -> [batch, tgt, src]
            )
            if attn_weights is not None:
                capture.cross_attn_weights[layer_idx].append(attn_weights.detach().cpu())
            return layer.dropout2(attn_out)
        return patched_mha_block

    def clear(self):
        for k in self.cross_attn_weights:
            self.cross_attn_weights[k] = []

    def remove(self):
        """Restore original _mha_block methods."""
        for layer_idx, layer in enumerate(self.model.transformer_decoder.layers):
            if layer_idx in self._originals:
                layer._mha_block = self._originals[layer_idx]
        self._originals = {}

    def decode_with_attention(self, memory):
        """Greedy decode one sequence, capturing attention at each step."""
        self.clear()
        input_token = torch.tensor([[1]], device=DEVICE)  # SOS
        generated_ids = []

        with torch.no_grad():
            for step in range(self.model.max_len):
                logits = self.model._decode_step(input_token, memory)
                next_token = logits.argmax(1).unsqueeze(1)
                generated_ids.append(next_token.item())
                input_token = torch.cat([input_token, next_token], dim=1)
                if next_token.item() == 2:  # EOS
                    break

        # Extract per-step attention: for each layer, get last position's weights
        per_step_per_layer = {}
        for layer_idx, weight_list in self.cross_attn_weights.items():
            steps = []
            for step_idx, w in enumerate(weight_list):
                # w: [1, tgt_len_at_that_step, 4]
                # The last position is the one generating the new token
                last_pos = w[0, -1, :]  # [4] attention over memory tokens
                steps.append(last_pos.numpy())
            per_step_per_layer[layer_idx] = np.array(steps) if steps else np.zeros((0, 4))

        return generated_ids, per_step_per_layer


def run_attention_analysis(model, regressor, test_df, vocab, output_dir, limit=100):
    """Extract and visualize cross-attention patterns."""
    print("\n📊 Part 1: Cross-Attention Analysis")
    os.makedirs(output_dir, exist_ok=True)
    inv_vocab = {v: k for k, v in vocab.items()}
    feat_cols = [c for c in test_df.columns if c not in [
        'benchmark_name', 'key', 'source_path', 'local_path', 'original_path'
    ]]

    capture = AttentionCapture(model)
    capture.install()

    # Collect attention patterns across benchmarks
    all_attention_by_layer = defaultdict(list)  # layer -> list of [steps, 4] arrays
    all_attention_by_pass = defaultdict(lambda: defaultdict(list))  # pass_name -> layer -> [4] vectors
    all_pass_sequences = []
    benchmark_examples = []
    n_layers = len(model.transformer_decoder.layers)

    rows = list(test_df.iterrows())[:limit]
    for idx, (_, row) in enumerate(rows):
        name = row['benchmark_name']
        raw_feats = row[feat_cols].values.astype(np.float32)
        prompts = get_target_prompts(regressor, raw_feats.reshape(1, -1))
        target = prompts[-1] if prompts else 1.2  # Use XGBoost-predicted prompt

        memory = _build_encoder_memory(model, row, target)
        token_ids, per_step_per_layer = capture.decode_with_attention(memory)
        passes = _tokens_to_passes(token_ids, inv_vocab)
        all_pass_sequences.append(passes)

        for layer_idx in range(n_layers):
            attn = per_step_per_layer.get(layer_idx, np.zeros((0, 4)))
            if attn.shape[0] > 0:
                all_attention_by_layer[layer_idx].append(attn)

                # Map attention to pass names
                for step_idx, pass_name in enumerate(passes):
                    if step_idx < attn.shape[0]:
                        all_attention_by_pass[pass_name][layer_idx].append(attn[step_idx])

        # Save a few example heatmaps
        if idx < 5 and passes:
            benchmark_examples.append((name, passes, per_step_per_layer))

        if (idx + 1) % 25 == 0:
            print(f"   Processed {idx+1}/{len(rows)} benchmarks")

    capture.remove()

    # ---- PLOT 1: Aggregated attention across all benchmarks, per layer ----
    fig, axes = plt.subplots(1, n_layers, figsize=(5 * n_layers, 5), sharey=True)
    if n_layers == 1:
        axes = [axes]
    for layer_idx in range(n_layers):
        ax = axes[layer_idx]
        if all_attention_by_layer[layer_idx]:
            # Average across all steps and benchmarks
            all_steps = np.concatenate(all_attention_by_layer[layer_idx], axis=0)  # [total_steps, 4]
            mean_attn = all_steps.mean(axis=0)
            std_attn = all_steps.std(axis=0)

            bars = ax.bar(range(4), mean_attn, yerr=std_attn, capsize=5,
                         color=['#2196F3', '#4CAF50', '#FF9800', '#E91E63'], alpha=0.85)
            ax.set_xticks(range(4))
            ax.set_xticklabels(MEMORY_TOKEN_SHORT, fontsize=10)
            ax.set_title(f"Layer {layer_idx + 1}", fontsize=13, fontweight='bold')
            if layer_idx == 0:
                ax.set_ylabel("Mean Attention Weight", fontsize=12)
            ax.set_ylim(0, 1)
            # Add value labels
            for bar, val in zip(bars, mean_attn):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.3f}', ha='center', fontsize=9)
    fig.suptitle("Cross-Attention Distribution Over Memory Tokens\n(Averaged Across All Benchmarks & Decode Steps)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "attention_by_layer.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: attention_by_layer.png")

    # ---- PLOT 2: Attention per LLVM pass type (last layer, most interpretable) ----
    last_layer = n_layers - 1
    pass_attention_data = {}
    for pass_name, layer_dict in all_attention_by_pass.items():
        if last_layer in layer_dict and len(layer_dict[last_layer]) >= 5:
            vecs = np.array(layer_dict[last_layer])
            pass_attention_data[pass_name] = vecs.mean(axis=0)

    if pass_attention_data:
        sorted_passes = sorted(pass_attention_data.keys(),
                               key=lambda p: pass_attention_data[p][0], reverse=True)  # sort by GNN attention
        n_passes = len(sorted_passes)

        fig, ax = plt.subplots(figsize=(max(10, n_passes * 0.6), 6))
        x = np.arange(n_passes)
        width = 0.2
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
        for i, (token_name, color) in enumerate(zip(MEMORY_TOKEN_SHORT, colors)):
            vals = [pass_attention_data[p][i] for p in sorted_passes]
            ax.bar(x + i * width, vals, width, label=token_name, color=color, alpha=0.85)
        ax.set_xticks(x + 1.5 * width)
        ax.set_xticklabels(sorted_passes, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel("Mean Attention Weight (Layer 4)", fontsize=12)
        ax.set_title("Cross-Attention by LLVM Pass Type\n(Which features each pass relies on)",
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "attention_by_pass.png"), dpi=200, bbox_inches='tight')
        plt.close()
        print(f"   Saved: attention_by_pass.png")

    # ---- PLOT 3: Example per-benchmark heatmaps ----
    for name, passes, per_step in benchmark_examples:
        last_attn = per_step.get(last_layer, np.zeros((0, 4)))
        if last_attn.shape[0] == 0 or len(passes) == 0:
            continue
        n_steps = min(len(passes), last_attn.shape[0])
        heatmap_data = last_attn[:n_steps, :]

        fig, ax = plt.subplots(figsize=(6, max(3, n_steps * 0.4)))
        im = ax.imshow(heatmap_data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(MEMORY_TOKEN_SHORT, fontsize=10)
        ax.set_yticks(range(n_steps))
        ax.set_yticklabels(passes[:n_steps], fontsize=8)
        ax.set_xlabel("Memory Token", fontsize=11)
        ax.set_ylabel("Generated Pass (decode order →)", fontsize=11)
        ax.set_title(f"Attention Heatmap: {name}", fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Attention Weight')
        # Annotate cells
        for i in range(n_steps):
            for j in range(4):
                ax.text(j, i, f'{heatmap_data[i,j]:.2f}', ha='center', va='center', fontsize=7,
                       color='white' if heatmap_data[i,j] > 0.5 else 'black')
        plt.tight_layout()
        safe_name = name.replace('/', '_').replace(' ', '_')
        plt.savefig(os.path.join(output_dir, f"attention_heatmap_{safe_name}.png"), dpi=200, bbox_inches='tight')
        plt.close()
    print(f"   Saved: {len(benchmark_examples)} example heatmaps")

    # ---- PLOT 4: Attention evolution across decode steps ----
    if all_attention_by_layer[last_layer]:
        # Pad all sequences to same length, then average
        max_steps = max(a.shape[0] for a in all_attention_by_layer[last_layer])
        max_steps = min(max_steps, 25)  # cap at max_len
        padded = []
        for a in all_attention_by_layer[last_layer]:
            if a.shape[0] >= 2:
                # Pad shorter sequences by repeating last step
                if a.shape[0] < max_steps:
                    pad = np.tile(a[-1:], (max_steps - a.shape[0], 1))
                    a = np.concatenate([a, pad], axis=0)
                padded.append(a[:max_steps])
        if padded:
            avg_evolution = np.mean(padded, axis=0)  # [max_steps, 4]
            fig, ax = plt.subplots(figsize=(10, 5))
            for i, (name, color) in enumerate(zip(MEMORY_TOKEN_SHORT,
                                                    ['#2196F3', '#4CAF50', '#FF9800', '#E91E63'])):
                ax.plot(range(max_steps), avg_evolution[:, i], label=name, color=color, linewidth=2)
            ax.set_xlabel("Decode Step", fontsize=12)
            ax.set_ylabel("Mean Attention Weight", fontsize=12)
            ax.set_title("Attention Evolution Across Decode Steps (Layer 4)\n(How feature reliance shifts as the sequence grows)",
                         fontsize=13, fontweight='bold')
            ax.legend(fontsize=11)
            ax.set_xlim(0, max_steps - 1)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "attention_evolution.png"), dpi=200, bbox_inches='tight')
            plt.close()
            print(f"   Saved: attention_evolution.png")

    # Save raw aggregated data
    summary = {}
    for layer_idx in range(n_layers):
        if all_attention_by_layer[layer_idx]:
            all_steps = np.concatenate(all_attention_by_layer[layer_idx], axis=0)
            summary[f"layer_{layer_idx+1}"] = {
                name: float(all_steps[:, i].mean())
                for i, name in enumerate(MEMORY_TOKEN_SHORT)
            }
    summary["per_pass"] = {
        p: {name: float(v[i]) for i, name in enumerate(MEMORY_TOKEN_SHORT)}
        for p, v in pass_attention_data.items()
    }
    with open(os.path.join(output_dir, "attention_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"   Saved: attention_summary.json")


# =====================================================================
# PART 2: SHAP FOR XGBOOST
# =====================================================================
def run_shap_analysis(regressor, test_df, output_dir):
    """SHAP feature importance for the XGBoost speedup predictor."""
    print("\n📊 Part 2: SHAP Feature Importance (XGBoost)")
    os.makedirs(output_dir, exist_ok=True)

    try:
        import shap
    except ImportError:
        print("   ⚠️  SHAP not installed. Run: pip install shap")
        return

    feat_cols = [c for c in test_df.columns if c not in [
        'benchmark_name', 'key', 'source_path', 'local_path', 'original_path'
    ]]
    X = test_df[feat_cols].values.astype(np.float32)
    feature_names = list(feat_cols)

    # Pad to match XGBoost model's expected feature count if needed
    n_model_features = regressor.num_features()
    if X.shape[1] < n_model_features:
        pad_width = n_model_features - X.shape[1]
        X = np.hstack([X, np.zeros((X.shape[0], pad_width), dtype=np.float32)])
        feature_names += [f"_pad_{i}" for i in range(pad_width)]

    # Group features by modality (only original features, not padding)
    gnn_mask = [c.startswith('gnn_') for c in feature_names]
    sem_mask = [c.startswith('embed_') for c in feature_names]
    stat_mask = [not c.startswith('gnn_') and not c.startswith('embed_') and not c.startswith('_pad_')
                 for c in feature_names]

    # SHAP TreeExplainer
    explainer = shap.TreeExplainer(regressor)
    dmatrix = xgb.DMatrix(X, feature_names=feature_names)
    shap_values = explainer.shap_values(dmatrix)

    # ---- PLOT 1: Group-level SHAP importance ----
    gnn_importance = np.abs(shap_values[:, gnn_mask]).sum(axis=1).mean()
    sem_importance = np.abs(shap_values[:, sem_mask]).sum(axis=1).mean()
    stat_importance = np.abs(shap_values[:, stat_mask]).sum(axis=1).mean()
    total = gnn_importance + sem_importance + stat_importance

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    groups = ['GNN (256d)', 'Semantic (100d)', 'Static (18d)']
    vals = [gnn_importance, sem_importance, stat_importance]
    pcts = [v / total * 100 for v in vals]
    colors = ['#2196F3', '#4CAF50', '#FF9800']
    bars = ax1.bar(groups, pcts, color=colors, alpha=0.85)
    for bar, pct in zip(bars, pcts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{pct:.1f}%', ha='center', fontsize=12, fontweight='bold')
    ax1.set_ylabel("Share of Total |SHAP| Importance (%)", fontsize=12)
    ax1.set_title("Feature Group Importance (XGBoost)\nfor Predicting Target Speedup",
                  fontsize=13, fontweight='bold')
    ax1.set_ylim(0, max(pcts) * 1.2)

    # Pie chart
    ax2.pie(vals, labels=groups, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11})
    ax2.set_title("Feature Modality Contribution\n(Proportional SHAP Importance)",
                  fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_group_importance.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: shap_group_importance.png")

    # ---- PLOT 2: Top 20 individual features ----
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:20]
    top_names = [feature_names[i] for i in top_indices]
    top_vals = mean_abs_shap[top_indices]

    # Color by group
    top_colors = []
    for name in top_names:
        if name.startswith('gnn_'):
            top_colors.append('#2196F3')
        elif name.startswith('embed_'):
            top_colors.append('#4CAF50')
        else:
            top_colors.append('#FF9800')

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = range(len(top_names) - 1, -1, -1)
    ax.barh(y_pos, top_vals, color=top_colors, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=10)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title("Top 20 Most Important Features (XGBoost)\nColored by Modality: Blue=GNN, Green=Semantic, Orange=Static",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_top20_features.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: shap_top20_features.png")

    # ---- PLOT 3: SHAP beeswarm for static features (most interpretable) ----
    stat_cols = [c for c in feature_names if not c.startswith('gnn_') and not c.startswith('embed_') and not c.startswith('_pad_')]
    stat_idx = [feature_names.index(c) for c in stat_cols]
    shap_stat = shap_values[:, stat_idx]
    X_stat = X[:, stat_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    shap_obj = shap.Explanation(values=shap_stat, data=X_stat, feature_names=stat_cols)
    shap.plots.beeswarm(shap_obj, show=False, max_display=18)
    plt.title("SHAP Beeswarm: Static Compiler Features\n(Red=high value, Blue=low value)",
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_beeswarm_static.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: shap_beeswarm_static.png")

    # Save numeric summary
    summary = {
        "group_importance_pct": {
            "GNN": round(float(gnn_importance / total * 100), 2),
            "Semantic": round(float(sem_importance / total * 100), 2),
            "Static": round(float(stat_importance / total * 100), 2),
        },
        "top_20_features": [
            {"feature": name, "mean_abs_shap": round(float(val), 6)}
            for name, val in zip(top_names, top_vals)
        ]
    }
    with open(os.path.join(output_dir, "shap_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"   Saved: shap_summary.json")


# =====================================================================
# PART 3: PASS SEQUENCE PATTERN ANALYSIS
# =====================================================================
def run_pattern_analysis(iter_tag, output_dir):
    """Analyze pass sequences from existing evaluation results."""
    print("\n📊 Part 3: Pass Sequence Pattern Analysis")
    os.makedirs(output_dir, exist_ok=True)

    # Load evaluation results
    results_path = os.path.join(CURRENT_DIR, "test_runs", f"{iter_tag}_all", "results_50.csv")
    if not os.path.exists(results_path):
        # Try other paths
        results_path = os.path.join(CURRENT_DIR, "test_runs", f"{iter_tag}_v2", "results_50.csv")
    if not os.path.exists(results_path):
        print(f"   ⚠️  No evaluation results found at {results_path}")
        return

    df = pd.read_csv(results_path)
    print(f"   Loaded {len(df)} benchmark results")

    # Parse pass sequences
    all_passes = []
    all_seqs = []
    speedup_by_seq = {}
    pass_speedups = defaultdict(list)  # pass_name -> list of speedups where it appears

    for _, row in df.iterrows():
        seq = str(row['seq']).split(',')
        seq = [p.strip() for p in seq if p.strip()]
        all_seqs.append(seq)
        all_passes.extend(seq)
        speedup_by_seq[tuple(seq)] = row['speedup']
        for p in set(seq):  # unique per benchmark
            pass_speedups[p].append(row['speedup'])

    # ---- PLOT 1: Pass frequency ----
    pass_counts = Counter(all_passes)
    sorted_passes = pass_counts.most_common()
    names = [p[0] for p in sorted_passes]
    counts = [p[1] for p in sorted_passes]

    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.5), 6))
    ax.bar(range(len(names)), counts, color='#2196F3', alpha=0.85)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel("Frequency (total occurrences)", fontsize=12)
    ax.set_title(f"LLVM Pass Frequency in Predicted Sequences\n({len(df)} benchmarks, decode-mode=all)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pass_frequency.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: pass_frequency.png")

    # ---- PLOT 2: Pass co-occurrence matrix ----
    unique_passes = sorted(set(all_passes))
    n_unique = len(unique_passes)
    cooccurrence = np.zeros((n_unique, n_unique))
    pass_to_idx = {p: i for i, p in enumerate(unique_passes)}

    for seq in all_seqs:
        unique_in_seq = list(set(seq))
        for i, p1 in enumerate(unique_in_seq):
            for p2 in unique_in_seq[i+1:]:
                cooccurrence[pass_to_idx[p1], pass_to_idx[p2]] += 1
                cooccurrence[pass_to_idx[p2], pass_to_idx[p1]] += 1

    fig, ax = plt.subplots(figsize=(max(10, n_unique * 0.6), max(8, n_unique * 0.5)))
    im = ax.imshow(cooccurrence, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(n_unique))
    ax.set_xticklabels(unique_passes, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(n_unique))
    ax.set_yticklabels(unique_passes, fontsize=9)
    ax.set_title("Pass Co-occurrence Matrix\n(How often pairs appear in the same sequence)",
                 fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Co-occurrence Count')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pass_cooccurrence.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: pass_cooccurrence.png")

    # ---- PLOT 3: Pass vs. speedup ----
    pass_mean_speedup = {p: np.mean(spds) for p, spds in pass_speedups.items()}
    pass_win_rate = {p: np.mean([s > 1.0 for s in spds]) * 100 for p, spds in pass_speedups.items()}

    sorted_by_speedup = sorted(pass_mean_speedup.items(), key=lambda x: x[1], reverse=True)
    p_names = [x[0] for x in sorted_by_speedup]
    p_speedups = [x[1] for x in sorted_by_speedup]
    p_winrates = [pass_win_rate[p] for p in p_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Mean speedup when pass is present
    colors_spd = ['#4CAF50' if s > 1.0 else '#F44336' for s in p_speedups]
    ax1.barh(range(len(p_names)-1, -1, -1), p_speedups, color=colors_spd, alpha=0.85)
    ax1.axvline(1.0, color='black', linestyle='--', alpha=0.5)
    ax1.set_yticks(range(len(p_names)-1, -1, -1))
    ax1.set_yticklabels(p_names, fontsize=10)
    ax1.set_xlabel("Mean Speedup (when pass is in sequence)", fontsize=11)
    ax1.set_title("Mean Speedup by Pass Presence", fontsize=13, fontweight='bold')

    # Win rate when pass is present
    colors_wr = ['#4CAF50' if w > 50 else '#F44336' for w in p_winrates]
    ax2.barh(range(len(p_names)-1, -1, -1), p_winrates, color=colors_wr, alpha=0.85)
    ax2.axvline(50, color='black', linestyle='--', alpha=0.5)
    ax2.set_yticks(range(len(p_names)-1, -1, -1))
    ax2.set_yticklabels(p_names, fontsize=10)
    ax2.set_xlabel("Win Rate % (when pass is in sequence)", fontsize=11)
    ax2.set_title("Win Rate by Pass Presence", fontsize=13, fontweight='bold')

    fig.suptitle("Pass-Level Performance Analysis", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pass_vs_speedup.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: pass_vs_speedup.png")

    # ---- PLOT 4: Sequence length distribution ----
    seq_lengths = [len(s) for s in all_seqs]
    speedups = df['speedup'].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.hist(seq_lengths, bins=range(1, max(seq_lengths)+2), color='#2196F3', alpha=0.85, edgecolor='white')
    ax1.set_xlabel("Sequence Length (# passes)", fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Distribution of Predicted Sequence Lengths", fontsize=13, fontweight='bold')

    ax2.scatter(seq_lengths, speedups, alpha=0.3, s=10, c='#2196F3')
    ax2.axhline(1.0, color='red', linestyle='--', alpha=0.5)
    ax2.set_xlabel("Sequence Length", fontsize=12)
    ax2.set_ylabel("Speedup vs -O3", fontsize=12)
    ax2.set_title("Sequence Length vs. Achieved Speedup", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sequence_analysis.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: sequence_analysis.png")

    # ---- PLOT 5: Unique passes per sequence vs speedup ----
    unique_per_seq = [len(set(s)) for s in all_seqs]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(unique_per_seq, speedups, alpha=0.3, s=10, c='#4CAF50')
    ax.axhline(1.0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel("Unique Passes in Sequence", fontsize=12)
    ax.set_ylabel("Speedup vs -O3", fontsize=12)
    ax.set_title("Pass Diversity vs. Speedup", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "diversity_vs_speedup.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"   Saved: diversity_vs_speedup.png")

    # Save summary
    summary = {
        "total_benchmarks": len(df),
        "overall_win_rate": float((df['speedup'] > 1.0).mean() * 100),
        "overall_geomean": float(np.exp(np.log(df['speedup']).mean())),
        "avg_sequence_length": float(np.mean(seq_lengths)),
        "median_sequence_length": float(np.median(seq_lengths)),
        "unique_passes_used": len(unique_passes),
        "pass_frequency": dict(pass_counts.most_common()),
        "pass_mean_speedup": {p: round(v, 4) for p, v in pass_mean_speedup.items()},
        "pass_win_rate": {p: round(v, 2) for p, v in pass_win_rate.items()},
    }
    with open(os.path.join(output_dir, "pattern_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"   Saved: pattern_summary.json")


# =====================================================================
# MAIN
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="XAI Visualization Suite")
    parser.add_argument("--iter", required=True, help="Iteration tag (e.g., i4)")
    parser.add_argument("--limit", type=int, default=200, help="Number of benchmarks for attention analysis")
    parser.add_argument("--only", choices=["attention", "shap", "patterns"],
                        help="Run only one analysis type")
    args = parser.parse_args()

    output_base = os.path.join(CURRENT_DIR, "test_runs", f"{args.iter}_xai")
    os.makedirs(output_base, exist_ok=True)
    print(f"🔍 XAI VISUALIZATION SUITE | iter={args.iter} | output={output_base}")
    print(f"   Device: {DEVICE}")

    analyses = [args.only] if args.only else ["attention", "shap", "patterns"]

    if "attention" in analyses or "shap" in analyses:
        model, regressor, test_df, vocab, artifacts = load_data(args.iter, limit=args.limit)
        print(f"   Loaded {len(test_df)} test benchmarks")

    if "attention" in analyses:
        run_attention_analysis(model, regressor, test_df, vocab,
                              os.path.join(output_base, "attention"), limit=args.limit)

    if "shap" in analyses:
        run_shap_analysis(regressor, test_df,
                          os.path.join(output_base, "shap"))

    if "patterns" in analyses:
        run_pattern_analysis(args.iter, os.path.join(output_base, "patterns"))

    print(f"\n✅ XAI visualization complete! All outputs in: {output_base}")


if __name__ == "__main__":
    main()
