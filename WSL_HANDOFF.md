# WSL Claude Code Handoff — Beam Search Evaluation

## What This Is
You are continuing work on an AI-driven LLVM optimization recommender (Final Year Project). The model predicts custom sequences of LLVM 18 optimization passes to outperform `-O3`. Previous sessions (on Windows) implemented **beam search + temperature sampling** to fix greedy decoding mode collapse. Now you need to: install dependencies, fix a minor bug, add safety features, and run the evaluation.

## Project Location
```
/mnt/x/DJ Sanghvi/FYP/RL/           # Main RL directory (run from here)
/mnt/x/DJ Sanghvi/FYP/RL/RL_GAT2T/  # READ-ONLY original — NEVER modify
/mnt/x/DJ Sanghvi/FYP/RL/RL_GAT2T2/ # Working copy — ALL edits go here
```

## What's Already Done (Steps 1-3 complete)
- `RL_GAT2T2/final_model_v2.py` — Added `_decode_step()`, `generate_beam()`, `generate_sample()` methods to `CompilerPolicyV2`
- `RL_GAT2T2/worker_3_evaluate_v2.py` — Added `predict_sequences_beam()`, `predict_sequences_sample()`, `get_all_candidates()`, updated `evaluate_candidate()` with multi-candidate evaluation, added CLI flags `--decode-mode`, `--beam-width`, `--temperature`, `--top-k`, `--num-samples`

## What You Need To Do

### Task 1: Install System Dependencies
```bash
sudo apt-get update && sudo apt-get install -y build-essential clang lld llvm python3 python3-pip python3-venv
```
Verify: `clang --version` (need 11+, Ubuntu 24.04 ships 18) and `opt --version`

### Task 2: Python Virtual Environment
```bash
python3 -m venv ~/.fyp_venv
source ~/.fyp_venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install xgboost pandas numpy matplotlib seaborn tqdm
```
CPU-only PyTorch is sufficient (25-token vocabulary, inference only).

### Task 3: Smoke Test Imports
```bash
cd "/mnt/x/DJ Sanghvi/FYP/RL/"
python3 -c "import torch, xgboost, pandas; from RL_GAT2T2.final_model_v2 import CompilerPolicyV2; print('OK')"
```

### Task 4: Fix Polybench Path Bug
In `RL_GAT2T2/worker_3_evaluate_v2.py`:
- **Line ~336**: Remove `.replace("polybench/", "polybench_full/")` — `polybench_full` directory doesn't exist, only `polybench` does
- **Line ~346**: Change `polybench_full/utilities` to `polybench/utilities`

### Task 5: Add Checkpoint/Resume + Safety
In `RL_GAT2T2/worker_3_evaluate_v2.py`, add:

1. **Periodic checkpoint saving**: Save results CSV every 25 benchmarks inside `evaluate_candidate()`:
   ```python
   checkpoint_path = os.path.join(output_dir, f"checkpoint_{model_key}.csv")
   # After each results.append():
   if len(results) % 25 == 0:
       pd.DataFrame(results).to_csv(checkpoint_path, index=False)
   ```

2. **Resume from checkpoint**: At start of `evaluate_candidate()`, load existing checkpoint and skip completed benchmarks:
   ```python
   completed_benchmarks = set()
   if resume and os.path.exists(checkpoint_path):
       existing = pd.read_csv(checkpoint_path)
       results = existing.to_dict('records')
       completed_benchmarks = set(existing['benchmark'])
   # In loop: if name in completed_benchmarks: continue
   ```

3. **Graceful Ctrl+C**: Wrap benchmark loop with `KeyboardInterrupt` handler that saves partial results.

4. **Progress log file**: Write a `progress.log` in `output_dir` updated every benchmark, `tail -f` friendly:
   ```
   [2026-04-13 14:32:05] Benchmark 47/1500 | Win Rate: 82.3% | Geo: 1.052 | Last: algo_c_alaw_0 (1.12x)
   ```

5. **CLI flag**: Add `--no-resume` to argparse to start fresh.

### Task 6: Run Evaluation (progressive)
Always run from: `cd "/mnt/x/DJ Sanghvi/FYP/RL/"`

**Phase 1 — Smoke test (5 min):**
```bash
python3 -m RL_GAT2T2.worker_3_evaluate_v2 --iter i4 --limit 10 --decode-mode greedy
```
Check: models load, C files compile, results appear in `RL_GAT2T2/test_runs/i4_v2/`

**Phase 2 — Beam search (15 min):**
```bash
python3 -m RL_GAT2T2.worker_3_evaluate_v2 --iter i4 --limit 20 --decode-mode beam
```
Check: multiple candidate sequences per benchmark

**Phase 3 — All strategies (20 min):**
```bash
python3 -m RL_GAT2T2.worker_3_evaluate_v2 --iter i4 --limit 20 --decode-mode all
```
Compare win rates

**Phase 4 — Full run (3-6 hours, background):**
```bash
python3 -m RL_GAT2T2.worker_3_evaluate_v2 --iter i4 --limit 1500 --decode-mode all
```
Monitor: `tail -f RL_GAT2T2/test_runs/i4_v2/progress.log`

## Key Architecture Details

### Model: CompilerPolicyV2 (`final_model_v2.py`)
- Multi-token memory: 4 cross-attention tokens [GNN(256d), Semantic(100d), Static(18d), Reward(1d)]
- Decoder: 4-layer Transformer with RMSNorm, GELU, 8 heads
- Vocabulary: 25 tokens (PAD=0, SOS=1, EOS=2, 22 LLVM passes)
- Max sequence length: 25 tokens

### Evaluation: worker_3_evaluate_v2.py
- Loads XGBoost regressor (`GAT2T_i4_xgb.json`) for target speedup prediction
- Loads multiple epoch checkpoints (only `GAT2T_i4_50.pth` exists for i4)
- Per benchmark: baseline O3 timing → generate candidates → compile each → time → record best speedup
- Features from `data/features_clean.csv` (374 cols: 256 gnn_ + 100 embed_ + 18 static)
- Test split: `data/splits/test_benchmarks.txt` (1905 benchmarks)
- Benchmark source paths from `dataset_14k_prep/clean_manifest.csv` (paths use `/mnt/x/`)

### Critical Constraint
**NEVER modify anything in `RL_GAT2T/`** — it is the read-only original. All work in `RL_GAT2T2/`.

## Files to Read First
1. `RL_GAT2T2/worker_3_evaluate_v2.py` — The main file you'll modify and run
2. `RL_GAT2T2/final_model_v2.py` — Model architecture (read-only reference)
3. This file (`WSL_HANDOFF.md`) — You're reading it now
