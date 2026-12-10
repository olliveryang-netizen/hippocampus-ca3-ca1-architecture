import json
import os
import pandas as pd

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"

df_conn = pd.read_csv(os.path.join(RES_DIR, "allen_connectivity_ca3_summary.csv"))
print("=== Primary CA3 (463) Experiments ===")
prim = df_conn[df_conn["is_primary_ca3"]].sort_values(["sex", "ca1_ipsi_density"], ascending=[True, False])
print(prim[["ds_id", "sex", "strain", "donor_name", "ca3_inj_density", "ca1_ipsi_density", "ca1_contra_density"]].to_string(index=False))

# Check GSE283483 exact columns
df_cnt = pd.read_csv(os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz"), sep="\t", nrows=5)
print("\n=== GSE283483 first 3 cols & CA1/CA3 sample cols ===")
print(list(df_cnt.columns[:10]))
ca_cols = [c for c in df_cnt.columns if c.startswith("CA1_") or c.startswith("CA3_")]
print("CA1/CA3 sample count:", len(ca_cols))
print("Sample CA3 cols:", [c for c in ca_cols if c.startswith("CA3_")][:12])
