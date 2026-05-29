import os
import subprocess
import sys

# ================= CONFIGURATION =================
# Must match what you used in worker_scheduler.py
GCP_PROJECT_ID = "compiler-optimization-project"
GCP_REGION = "us-central1"
ARTIFACT_REPO = "compiler-repo"
IMAGE_NAME = "ga-ir-worker"
TAG = "vi1" 

IMAGE_URI = f"{GCP_REGION}-docker.pkg.dev/{GCP_PROJECT_ID}/{ARTIFACT_REPO}/{IMAGE_NAME}:{TAG}"

def run_cmd(cmd, description):
    print(f"\n--- {description} ---")
    print(f"CMD: {cmd}")
    try:
        # Run and stream output
        process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(f"   {line.strip()}")
        process.wait()
        
        if process.returncode != 0:
            print(f"❌ FAILED (Code {process.returncode})")
            return False
        return True
    except Exception as e:
        print(f"❌ EXECUTION ERROR: {e}")
        return False

def main():
    print(f"🐳 DOCKER FORENSICS: {IMAGE_URI}")
    
    # 1. Check if we need to pull
    # Try running a quick 'ls' inside the image. If image missing, Docker usually pulls automatically, 
    # but let's be explicit if we are using the remote tag.
    
    # 2. FILE SYSTEM CHECK
    # We look into /app and /app/ir_files to see if data exists
    cmd_ls = f"docker run --rm {IMAGE_URI} ls -R /app"
    print("Checking file structure inside container...")
    if not run_cmd(cmd_ls, "Listing /app Directory"):
        print("Could not run container. Do you need to run 'gcloud auth configure-docker us-central1-docker.pkg.dev'?")
        return

    # 3. COUNT CHECK
    cmd_count = f"docker run --rm {IMAGE_URI} sh -c 'ls /app/ir_files/*.ll | wc -l'"
    run_cmd(cmd_count, "Counting .ll files in /app/ir_files")

    # 4. SIMULATION RUN
    # We simulate Task Index 0. If files exist, this should produce GA output.
    print("\nSimulating Task 0 (Local Run)...")
    cmd_run = f"docker run --rm -e BATCH_TASK_INDEX=0 -e ITERATION_ID=debug_local {IMAGE_URI}"
    run_cmd(cmd_run, "Running Cloud Script Locally")

if __name__ == "__main__":
    main()
