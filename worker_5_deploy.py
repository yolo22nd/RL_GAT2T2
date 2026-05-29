import os
import sys
import subprocess
import json
import argparse
import time

# ================= CONFIGURATION =================
GCP_PROJECT_ID = "compiler-optimization-project"
GCP_REGION = "us-central1"
ARTIFACT_REPO = "compiler-repo"
IMAGE_NAME = "ga-ir-worker"

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(CURRENT_DIR)
FYP_ROOT = os.path.dirname(RL_DIR)

DOCKER_CONTEXT_DIR = os.path.join(FYP_ROOT, "dataset_14k_prep", "docker_context")
SEED_FILE = os.path.join(DOCKER_CONTEXT_DIR, "seed_sequences.json")

def run_shell(cmd, cwd=None):
    print(f"   [CMD] {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True, cwd=cwd)
        return True
    except subprocess.CalledProcessError:
        print("   ❌ Command Failed.")
        return False

def create_job_json(iteration, task_count, image_uri):
    job_id = f"ga-{iteration}-{int(time.time())}"
    
    job_spec = {
        "taskGroups": [
            {
                "taskCount": task_count,
                "parallelism": 24,
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": image_uri,
                                "entrypoint": "python3",
                                "commands": ["cloud_ga_ir.py"]
                            },
                            "environment": {
                                "variables": {
                                    "ITERATION_ID": iteration
                                }
                            }
                        }
                    ],
                    "computeResource": {
                        "cpuMilli": 2000, 
                        "memoryMib": 4096
                    },
                    "maxRetryCount": 1
                }
            }
        ],
        "logsPolicy": { "destination": "CLOUD_LOGGING" }
    }
    
    filename = f"job_ga_{iteration}.json"
    path = os.path.join(DOCKER_CONTEXT_DIR, filename)
    with open(path, 'w') as f:
        json.dump(job_spec, f, indent=2)
    return path, job_id

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", required=True, help="Next Iteration Tag (e.g., i3)")
    args = parser.parse_args()
    
    target_iter = args.iter # "i3"
    image_tag = f"v{target_iter}" # "vi3"
    image_uri = f"{GCP_REGION}-docker.pkg.dev/{GCP_PROJECT_ID}/{ARTIFACT_REPO}/{IMAGE_NAME}:{image_tag}"
    
    print(f"🚀 WORKER 5: DEPLOY ({target_iter})")
    
    # 1. Verify Seeds exist
    if not os.path.exists(SEED_FILE):
        print("❌ Seed file missing. Run worker_4_seed.py first.")
        sys.exit(1)
        
    with open(SEED_FILE, 'r') as f:
        seed_count = len(json.load(f))
    print(f"   Seeds Ready: {seed_count}")

    # 2. Build Image Locally
    print("\n🐳 Building Docker Image...")
    # Clean ignores
    ignore_file = os.path.join(DOCKER_CONTEXT_DIR, ".dockerignore")
    if os.path.exists(ignore_file): os.remove(ignore_file)
    
    if not run_shell(f"docker build -t {image_uri} .", cwd=DOCKER_CONTEXT_DIR):
        sys.exit(1)

    # 3. Verify Content
    print("\n🔍 Verifying Image Content...")
    try:
        check_cmd = f"docker run --rm {image_uri} sh -c 'ls /app/ir_files/*.ll | wc -l'"
        out = subprocess.check_output(check_cmd, shell=True).decode().strip()
        count = int(out)
        print(f"   Files inside image: {count}")
        
        if count < seed_count * 0.9:
            print("❌ CRITICAL: Image is empty or missing files. Aborting.")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        sys.exit(1)

    # 4. Push
    print("\n☁️ Pushing Image...")
    if not run_shell(f"docker push {image_uri}"): sys.exit(1)

    # 5. Submit
    print("\n⚡ Submitting Job...")
    job_file, job_id = create_job_json(target_iter, seed_count, image_uri)
    
    submit_cmd = (
        f"gcloud batch jobs submit {job_id} "
        f"--location={GCP_REGION} "
        f"--config={os.path.basename(job_file)}"
    )
    
    if run_shell(submit_cmd, cwd=DOCKER_CONTEXT_DIR):
        print("\n" + "="*50)
        print(f"✅ JOB SUBMITTED: {job_id}")
        print(f"   Use 'python3 worker_1_harvest.py --job_id {job_id} --iter {target_iter}' to track.")
        print("="*50)
    else:
        print("❌ Submission Failed.")

    # SAVE JOB ID
    job_id_file = os.path.join(CURRENT_DIR, "last_job_id.txt")
    with open(job_id_file, "w") as f:
        f.write(job_id)


if __name__ == "__main__":
    main()
