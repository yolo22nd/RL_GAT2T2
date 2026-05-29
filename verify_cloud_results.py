import os
from google.cloud import storage
import pandas as pd
import io
import random

# ================= CONFIGURATION =================
BUCKET_NAME = "compiler-data-bucket-om123"
PREFIX = "ga_results_i1/" # Ensure this matches your cloud_ga_ir.py ITERATION_ID

def main():
    print(f"🔍 INSPECTING CLOUD RESULTS: gs://{BUCKET_NAME}/{PREFIX}")
    print("-" * 50)

    try:
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blobs = list(bucket.list_blobs(prefix=PREFIX))
    except Exception as e:
        print(f"❌ Connection Failed: {e}")
        return

    csv_blobs = [b for b in blobs if b.name.endswith('.csv')]
    
    print(f"   Total Files Found: {len(csv_blobs)}")
    
    if len(csv_blobs) == 0:
        print("⚠️  No CSVs found yet. Job might be warming up or failing before upload.")
        return

    # Pick 5 random files to inspect
    sample_size = min(5, len(csv_blobs))
    samples = random.sample(csv_blobs, sample_size)

    print(f"\n📊 ANALYZING {sample_size} SAMPLES:\n")

    for blob in samples:
        print(f"📄 File: {os.path.basename(blob.name)}")
        
        # Download data into memory
        content = blob.download_as_text()
        if not content.strip():
            print("   ❌ EMPTY FILE!")
            continue
            
        try:
            df = pd.read_csv(io.StringIO(content))
            
            # 1. Generation Check
            gens = df['generation'].max()
            row_count = len(df)
            print(f"   • Rows: {row_count} | Max Gen: {gens} (Expected ~20)")
            
            # 2. Speedup Check
            max_spd = df['speedup'].max()
            avg_spd = df['speedup'].mean()
            print(f"   • Max Speedup: {max_spd:.4f}x")
            
            # 3. Validity Check
            if max_spd > 1.0:
                print(f"   ✅ FOUND IMPROVEMENT! ({max_spd:.4f}x)")
            elif max_spd == 1.0:
                print("   ⚠️  Baseline matched (No improvement).")
            else:
                print("   ⚠️  Regressions only.")
                
            # 4. Sequence Check
            best_seq = df.loc[df['speedup'].idxmax()]['sequence']
            print(f"   • Best Seq: {best_seq[:50]}...")

        except Exception as e:
            print(f"   ❌ CSV Parsing Failed: {e}")
            print(f"   Raw Content Preview: {content[:100]}")
        
        print("-" * 30)

if __name__ == "__main__":
    main()

