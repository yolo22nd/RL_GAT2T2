# ML-based Compiler Optimization: LLVM Pass-Sequence Prediction with Offline RL & Explainability

A Transformer-based policy that **predicts custom LLVM 18 optimization pass sequences** for a given program, trained with an iterative offline reinforcement-learning loop and explained with SHAP and cross-attention analysis.

> Final-year research project, B.Tech Computer Engineering, Dwarkadas J. Sanghvi College of Engineering (DJSCE), Group 27.

## Results

| Metric | Value |
|---|---|
| Win rate vs `-O3` (held-out) | **92.7%** |
| Geometric-mean speedup vs `-O3` | **1.188×** |
| Held-out benchmarks | **1,484** (PolyBench/C, RosettaCode, GCC Test Suite, AnghaBench) |
| Win rate at iteration 0 → final | 49.9% → 92.7% |

The jump from 49.9% to 92.7% came from the RL feedback loop, not from changes to the model architecture.

## How it works

```
 program (C) ──► LLVM IR ──► features ──► CompilerPolicyV2 ──► pass sequence ──► opt / clang ──► runtime
                               │              ▲                                                 │
                 ProGraML graph + GATv2Conv   │      Reward-Weighted Regression fine-tuning     │
                 semantic + static features   └──────── genetic-algorithm search on cloud ◄─────┘
```

- **Program representation.** Each program's LLVM IR is turned into a ProGraML graph (data flow, control flow, call edges) and encoded with **GATv2Conv** (3 layers, 2 heads) into a 256-d graph embedding. It's combined with semantic and static features into a **374-dimensional** multimodal feature vector.
- **Policy model.** `CompilerPolicyV2` (`final_model_v2.py`) is an autoregressive **Transformer decoder** (4 layers, 8 heads, d_model = 256) that generates the pass sequence token by token. It supports greedy, beam-search and temperature-sampling decoding.
- **Iterative Expert Loop (offline RL).** The model's predictions seed a **genetic-algorithm search** run on ~50 concurrent VMs on **Google Cloud Batch** (20 generations). The best sequences it discovers are used to fine-tune the model with **Reward-Weighted Regression**, and the loop repeats.
- **Explainability.** TreeSHAP on an XGBoost speedup regressor, and cross-attention analysis across decoder layers. GNN embeddings dominate speedup prediction (90.9%); semantic features matter most for pass selection (33–37%).

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1. Harvest | `worker_1_harvest.py` | Waits for cloud GA jobs, downloads and audits results, builds the training data |
| 2. Train | `worker_2_train_v2.py` | Fine-tunes the policy with a reward-weighted loss |
| 3. Evaluate | `worker_3_evaluate_v2.py` | Compiles and times candidate sequences (greedy / beam / sampling) vs `-O3` |
| 4. Seed | `worker_4_seed_v2.py` | Generates model-predicted seeds for the next GA round |
| 5. Deploy | `worker_5_deploy.py` | Creates and submits Google Cloud Batch jobs |
| XAI | `xai_visualize.py`, `xai_ablation.py` | Attention heatmaps, SHAP importance, modality ablation |

## Tech stack

PyTorch · TorchScript · GATv2Conv (graph neural networks) · Transformer decoder · LLVM 18 / Clang · ProGraML · Offline RL (Reward-Weighted Regression) · Genetic algorithms · Google Cloud Batch · XGBoost · SHAP · pandas · NumPy

## Running locally

Requires Ubuntu (or WSL) with LLVM/Clang 18 and Python 3:

```bash
sudo apt-get install -y build-essential clang lld llvm
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install xgboost pandas numpy matplotlib seaborn tqdm shap
```

Full cloud reproduction requires a Google Cloud project with Batch enabled.

## License

Apache 2.0. See [LICENSE](LICENSE).
