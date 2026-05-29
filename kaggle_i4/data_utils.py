import pandas as pd
import numpy as np
import os

def normalize_name(name_str):
    """
    Standardizes benchmark names to ensure keys match across files.
    Removes whitespace and ensures string format.
    """
    if pd.isna(name_str):
        return ""
    return str(name_str).strip()

def load_fused_dataset(feature_csv, label_csv):
    """
    Merges Features (X) and Labels (Y) robustly.
    Returns: DataFrame with features + 'opt_sequence' + 'speedup'
    """
    print(f"  [DataUtils] Loading Features: {os.path.basename(feature_csv)}")
    print(f"  [DataUtils] Loading Labels:   {os.path.basename(label_csv)}")
    
    # Load with explicit string types for names to prevent "001" -> 1 conversion issues
    df_feat = pd.read_csv(feature_csv, dtype={'benchmark_name': str})
    df_label = pd.read_csv(label_csv, dtype={'benchmark_name': str})
    
    # Normalize Keys
    df_feat['key'] = df_feat['benchmark_name'].apply(normalize_name)
    df_label['key'] = df_label['benchmark_name'].apply(normalize_name)
    
    # Handle column naming variations in labels
    if 'sequence' in df_label.columns and 'opt_sequence' not in df_label.columns:
        df_label.rename(columns={'sequence': 'opt_sequence'}, inplace=True)
    if 'speedup_vs_O3' in df_label.columns:
        df_label.rename(columns={'speedup_vs_O3': 'speedup'}, inplace=True)

    # Merge Inner (Only keep samples where we have BOTH features and labels)
    merged = pd.merge(df_feat, df_label, on='key', how='inner', suffixes=('', '_label'))
    
    # Cleanup duplicate columns from merge
    # If benchmark_name_label exists, drop it
    if 'benchmark_name_label' in merged.columns:
        merged.drop(columns=['benchmark_name_label'], inplace=True)
        
    # Drop the temp key
    merged.drop(columns=['key'], inplace=True)
    
    print(f"  [DataUtils] Merged Dataset Size: {len(merged)} samples.")
    return merged