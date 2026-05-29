import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Set headless plotting for WSL
plt.switch_backend('Agg')

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "test_runs", "i0")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "results.csv")
METRICS_JSON = os.path.join(OUTPUT_DIR, "summary.json")

def main():
    print(f"📊 ANALYZING RESULTS FROM: {RESULTS_CSV}")
    
    if not os.path.exists(RESULTS_CSV):
        print("❌ Results file not found.")
        return

    # 1. Load Data
    try:
        df = pd.read_csv(RESULTS_CSV)
    except Exception as e:
        print(f"❌ Failed to read CSV: {e}")
        return

    print(f"   Total Benchmarks Evaluated: {len(df)}")
    
    if len(df) == 0:
        print("⚠️ CSV is empty.")
        return

    # 2. Calculate Metrics
    # Filter valid speedups (avoid div by zero or negative nonsense if any)
    valid_df = df[df['speedup'] > 0.01].copy()
    
    # Geometric Mean
    geomean = np.exp(np.log(valid_df['speedup']).mean())
    avg_speedup = valid_df['speedup'].mean()
    win_rate = (valid_df['speedup'] > 1.0).mean() * 100
    
    stats = {
        "count": int(len(valid_df)),
        "geometric_mean": round(float(geomean), 4),
        "average_speedup": round(float(avg_speedup), 4),
        "max_speedup": round(float(valid_df['speedup'].max()), 4),
        "min_speedup": round(float(valid_df['speedup'].min()), 4),
        "win_rate_percent": round(float(win_rate), 2),
        "best_benchmark": valid_df.loc[valid_df['speedup'].idxmax(), 'benchmark']
    }

    # 3. Save Metrics
    with open(METRICS_JSON, "w") as f:
        json.dump(stats, f, indent=4)
    
    # 4. Generate Plots
    sns.set_theme(style="whitegrid")
    
    # A. Distribution Plot
    plt.figure(figsize=(10, 6))
    sns.histplot(valid_df['speedup'], kde=True, bins=30, color="blue")
    plt.axvline(1.0, color='r', linestyle='--', linewidth=2, label='Baseline (-O3)')
    plt.axvline(geomean, color='g', linestyle='-', linewidth=2, label=f'GeoMean ({geomean:.2f}x)')
    plt.title(f"Speedup Distribution (N={len(valid_df)})")
    plt.xlabel("Speedup (Higher is Better)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "dist_plot.png"))
    plt.close()

    # B. Top Wins Bar Chart
    top_15 = valid_df.nlargest(15, 'speedup')
    plt.figure(figsize=(12, 8))
    sns.barplot(data=top_15, y='benchmark', x='speedup', hue='benchmark', palette='viridis', legend=False)
    plt.axvline(1.0, color='r', linestyle='--')
    plt.title("Top 15 Optimization Wins")
    plt.xlabel("Speedup vs -O3")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_wins.png"))
    plt.close()

    # 5. Print Summary
    print("-" * 40)
    print(f"✅ Analysis Complete.")
    print(f"   Geometric Mean: {geomean:.4f}x")
    print(f"   Average Speedup: {avg_speedup:.4f}x")
    print(f"   Win Rate:       {win_rate:.2f}%")
    print(f"   Best Speedup:   {stats['max_speedup']}x ({stats['best_benchmark']})")
    print("-" * 40)
    print(f"📂 Outputs saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()