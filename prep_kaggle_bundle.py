import os
import shutil
import zipfile

# CONFIG
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) # RL/RL_GAT2T
STAGING_DIR = os.path.join(CURRENT_DIR, "kaggle_bundle")
ZIP_NAME = "compiler_rl_bundle.zip"

def copy_if_exists(src, dst):
    if os.path.exists(src):
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
            
def main():
    print("📦 Packing for Kaggle...")
    if os.path.exists(STAGING_DIR): shutil.rmtree(STAGING_DIR)
    os.makedirs(STAGING_DIR)
    
    # 1. Structure
    os.makedirs(os.path.join(STAGING_DIR, "data"))
    os.makedirs(os.path.join(STAGING_DIR, "saved_models"))
    os.makedirs(os.path.join(STAGING_DIR, "RL_GAT2T")) # Code
    
    # 2. Copy Data
    copy_if_exists(os.path.join(CURRENT_DIR, "data"), os.path.join(STAGING_DIR, "data"))
    
    # 3. Copy Artifacts (Only needed ones)
    copy_if_exists(os.path.join(CURRENT_DIR, "saved_models/i0_artifacts.pkl"), 
                   os.path.join(STAGING_DIR, "saved_models/i0_artifacts.pkl"))
    
    # Copy Previous Model (Optional)
    # copy_if_exists(os.path.join(CURRENT_DIR, "saved_models/GAT2T_i2_best.pth"), 
    #                os.path.join(STAGING_DIR, "saved_models/GAT2T_i2_best.pth"))

    # 4. Copy Code
    copy_if_exists(os.path.join(CURRENT_DIR, "final_model_v2.py"), os.path.join(STAGING_DIR, "RL_GAT2T/final_model_v2.py"))
    copy_if_exists(os.path.join(CURRENT_DIR, "worker_2_train_v2.py"), os.path.join(STAGING_DIR, "RL_GAT2T/worker_2_train_v2.py"))
    copy_if_exists(os.path.join(CURRENT_DIR, "data_utils.py"), os.path.join(STAGING_DIR, "data_utils.py"))

    # 5. Zip
    print("   Zipping...")
    shutil.make_archive(ZIP_NAME.replace(".zip", ""), 'zip', STAGING_DIR)
    
    print(f"✅ Created {ZIP_NAME}. Upload this to Kaggle Datasets.")

if __name__ == "__main__":
    main()
