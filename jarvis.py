import os
import sys
import json
import subprocess
import time

# ================= CONFIGURATION =================
STATE_FILE = "pipeline_state.json"
PYTHON_EXE = sys.executable

STEPS = {
    1: "HARVEST",
    2: "TRAIN (V2)",
    3: "EVALUATE (V2)",
    4: "SEED (V2)",
    5: "DEPLOY"
}

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return None

def save_state(iteration, step, job_id=None):
    state = {
        "iteration": iteration,
        "step": step,
        "job_id": job_id,
        "last_update": time.ctime()
    }
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)
    print(f"💾 State Saved: {iteration} | Step {step} ({STEPS[step]})")

def run_worker(script_name, args):
    cmd = [PYTHON_EXE, script_name] + args
    print(f"\n🚀 LAUNCHING: {script_name} {' '.join(args)}")
    print("-" * 50)
    
    ret = subprocess.call(cmd)
    
    if ret != 0:
        print(f"\n❌ WORKER FAILED (Code {ret}). HALTING PIPELINE.")
        sys.exit(1)
    print("\n✅ WORKER COMPLETE.")

def main():
    print("\n🌍 JARVIS V2: COMPILER OPTIMIZATION PIPELINE")
    print("============================================")
    
    state = load_state()
    
    if not state:
        print("❌ No state found.")
        return

    curr_iter = state['iteration']
    curr_step = state['step']
    job_id = state.get('job_id')
    
    # Calculate previous iteration logic (for training input)
    # If starting i3, prev is i2.
    # Note: worker_2 expects --prev_iter.
    prev_iter_num = int(curr_iter.replace("i", "")) - 1
    prev_iter = f"i{prev_iter_num}"
    
    print(f"📍 CURRENT STATE: {curr_iter} | Step {curr_step}: {STEPS[curr_step]}")
    
    # --- STEP 1: HARVEST ---
    if curr_step <= 1:
        if not job_id:
            print("❌ Missing Job ID for harvest.")
            return
        run_worker("worker_1_harvest.py", ["--job_id", job_id, "--iter", curr_iter, "--prev_data", f"data/rl_data_cumulative_{prev_iter}.csv"])
        save_state(curr_iter, 2, job_id)

    # --- STEP 2: TRAIN (V2) ---
    if curr_step <= 2:
        # Calls V2 Trainer
        run_worker("worker_2_train_v2.py", ["--iter", curr_iter, "--prev_iter", prev_iter])
        save_state(curr_iter, 3, job_id)

    # --- STEP 3: EVALUATE (V2) ---
    if curr_step <= 3:
        # Calls V2 Evaluator
        run_worker("worker_3_evaluate_v2.py", ["--iter", curr_iter, "--limit", "1500"])
        save_state(curr_iter, 4, job_id)

    # --- STEP 4: SEED (V2) ---
    if curr_step <= 4:
        print("\n" + "="*50)
        print(f"🛑 CHECKPOINT: Ready to Schedule {curr_iter} -> NEXT ITERATION")
        print("   This involves Docker Build & Cloud Deploy.")
        resp = input("   Proceed? [y/N]: ").strip().lower()
        if resp != 'y':
            print("   👋 Pausing pipeline. Run again to resume.")
            return

        # Calls V2 Seeder
        run_worker("worker_4_seed_v2.py", ["--iter", curr_iter])
        save_state(curr_iter, 5, job_id)

    # --- STEP 5: DEPLOY ---
    if curr_step <= 5:
        # Calculate next iter tag
        next_iter_num = int(curr_iter.replace("i", "")) + 1
        next_iter = f"i{next_iter_num}"
        
        run_worker("worker_5_deploy.py", ["--iter", next_iter])
        
        print("\n" + "="*50)
        print(f"✅ PIPELINE FINISHED FOR {curr_iter}.")
        print("👉 ACTION REQUIRED:")
        print(f"   1. Copy the new Job ID from above.")
        print(f"   2. Update {STATE_FILE}:")
        print(f'      "iteration": "{next_iter}", "step": 1, "job_id": "NEW_ID"')
        print("="*50)

if __name__ == "__main__":
    main()