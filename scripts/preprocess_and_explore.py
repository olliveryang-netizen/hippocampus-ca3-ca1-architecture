import gzip
import io
import json
import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"
os.makedirs(RES_DIR, exist_ok=True)

def explore_allen_connectivity():
    with open(os.path.join(DATA_DIR, "allen_ca3_connectivity.json")) as f:
        raw = json.load(f)
    rows = []
    for ds in raw.get("msg", []):
        spec = ds.get("specimen") or {}
        donor = spec.get("donor") or {}
        injs = spec.get("injections") or []
        prim_structs = [inj.get("primary_injection_structure_id") for inj in injs]
        # Only keep experiments where primary injection is CA3 (463) or CA3sp (495) or hippocampus
        prim_acronyms = [((inj.get("structure") or {}).get("acronym")) for inj in injs]
        unionizes = ds.get("projection_structure_unionizes") or []
        u_map = {}
        for u in unionizes:
            key = (u.get("structure_id"), u.get("hemisphere_id"), u.get("is_injection"))
            u_map[key] = u
        # Extract CA1 (382) non-injection projection: hem 2 (right/ipsi usually), hem 1 (left/contra), hem 3 (both)
        ca1_ipsi = u_map.get((382, 2, False), {})
        ca1_contra = u_map.get((382, 1, False), {})
        ca1_both = u_map.get((382, 3, False), {})
        ca1sp_ipsi = u_map.get((407, 2, False), {})
        ca3_inj = u_map.get((463, 2, True), {})
        rows.append({
            "ds_id": ds.get("id"),
            "sex": donor.get("sex"),
            "strain": donor.get("strain"),
            "donor_name": donor.get("name"),
            "weight_g": donor.get("weight_grams"),
            "prim_struct_ids": str(prim_structs),
            "is_primary_ca3": 463 in prim_structs,
            "ca3_inj_density": ca3_inj.get("projection_density"),
            "ca3_inj_vol": ca3_inj.get("projection_volume"),
            "ca1_ipsi_density": ca1_ipsi.get("projection_density"),
            "ca1_ipsi_intensity": ca1_ipsi.get("projection_intensity"),
            "ca1_contra_density": ca1_contra.get("projection_density"),
            "ca1_contra_intensity": ca1_contra.get("projection_intensity"),
            "ca1_both_density": ca1_both.get("projection_density"),
            "ca1sp_ipsi_density": ca1sp_ipsi.get("projection_density"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "allen_connectivity_ca3_summary.csv"), index=False)
    print("=== Allen Connectivity CA3 Summary ===")
    print("Total rows:", len(df), "Sex counts:", df["sex"].value_counts().to_dict())
    print("Primary CA3 (463) rows:", df["is_primary_ca3"].sum(), "by sex:", df[df["is_primary_ca3"]]["sex"].value_counts().to_dict())
    from scipy.stats import mannwhitneyu
    for subset_name, sub in [("All CA3-injected (n=84)", df), ("Primary CA3 (463)", df[df["is_primary_ca3"]])]:
        m = sub[sub["sex"] == "M"]["ca1_ipsi_density"].dropna()
        f = sub[sub["sex"] == "F"]["ca1_ipsi_density"].dropna()
        if len(m) > 2 and len(f) > 2:
            stat, p = mannwhitneyu(m, f)
            print(f"  {subset_name}: CA1 ipsi proj_density M(n={len(m)}, med={m.median():.4f}) vs F(n={len(f)}, med={f.median():.4f}), p={p:.4g}")
        mc = sub[sub["sex"] == "M"]["ca1_contra_density"].dropna()
        fc = sub[sub["sex"] == "F"]["ca1_contra_density"].dropna()
        if len(mc) > 2 and len(fc) > 2:
            stat, p = mannwhitneyu(mc, fc)
            print(f"  {subset_name}: CA1 contra proj_density M(n={len(mc)}, med={mc.median():.4f}) vs F(n={len(fc)}, med={fc.median():.4f}), p={p:.4g}")

def explore_allen_ish():
    with open(os.path.join(DATA_DIR, "allen_ish_panel.json")) as f:
        raw = json.load(f)
    rows = []
    for ds in raw:
        gene = ds.get("_query_gene")
        plane_id = ds.get("plane_of_section_id") # 1=coronal, 2=sagittal
        donor = (ds.get("specimen") or {}).get("donor") or {}
        for u in ds.get("structure_unionizes") or []:
            rows.append({
                "gene": gene,
                "ds_id": ds.get("id"),
                "plane_id": plane_id,
                "donor_sex": donor.get("sex"),
                "structure_id": u.get("structure_id"),
                "energy": u.get("expression_energy"),
                "density": u.get("expression_density"),
                "intensity": u.get("expression_intensity"),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "allen_ish_panel_unionizes.csv"), index=False)
    print("\n=== Allen ISH Panel Summary ===")
    print("Unique genes:", df["gene"].nunique(), "Total unionize records:", len(df))
    piv = df.groupby(["gene", "structure_id"])["energy"].mean().unstack()
    # 382=CA1, 463=CA3, 407=CA1sp, 495=CA3sp, 1089=HPF
    piv.columns = [{382:"CA1", 463:"CA3", 407:"CA1sp", 495:"CA3sp", 1089:"HPF"}.get(c, str(c)) for c in piv.columns]
    if "CA1sp" in piv.columns and "CA3sp" in piv.columns:
        piv["log2_CA1sp_vs_CA3sp"] = np.log2((piv["CA1sp"] + 1e-4) / (piv["CA3sp"] + 1e-4))
        piv["log2_CA1_vs_CA3"] = np.log2((piv["CA1"] + 1e-4) / (piv["CA3"] + 1e-4))
    piv.to_csv(os.path.join(RES_DIR, "allen_ish_ca1_ca3_ratios.csv"))
    print(piv[["CA3", "CA1", "CA3sp", "CA1sp", "log2_CA1sp_vs_CA3sp"]].dropna().sort_values("log2_CA1sp_vs_CA3sp", ascending=False).head(15))
    print("\nBottom (CA3-enriched):")
    print(piv[["CA3", "CA1", "CA3sp", "CA1sp", "log2_CA1sp_vs_CA3sp"]].dropna().sort_values("log2_CA1sp_vs_CA3sp", ascending=True).head(10))

def explore_gse283483():
    cnt_path = os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz")
    df = pd.read_csv(cnt_path, sep="\t", index_col=0)
    print("\n=== GSE283483 Raw Counts ===")
    print("Shape:", df.shape)
    print("Index sample:", list(df.index[:8]))
    # Check Fos and key genes
    for g in ["Fos", "Arc", "Egr1", "Npas4", "Esr1", "Esr2", "Ar", "Gper1", "Grin2b", "Bdnf", "Grik4", "Wfs1"]:
        matches = [idx for idx in df.index if str(idx).lower() == g.lower()]
        if matches:
            print(f"  Gene {g}: matched {matches[0]}, max={df.loc[matches[0]].max()}")
    # Parse column metadata
    cols_meta = []
    for c in df.columns:
        parts = c.split("_")
        region = parts[0]
        tp = parts[1] if len(parts) > 1 else ""
        cols_meta.append({"sample": c, "region": region, "timepoint": tp})
    m_df = pd.DataFrame(cols_meta)
    print("Regions:", m_df["region"].value_counts().to_dict())
    print("Timepoints:", m_df["timepoint"].value_counts().to_dict())

def explore_gse29378():
    mat_path = os.path.join(DATA_DIR, "GSE29378_series_matrix.txt.gz")
    gpl_path = os.path.join(DATA_DIR, "GPL6947.annot.gz")
    # Parse GPL6947
    probe_to_gene = {}
    with gzip.open(gpl_path, "rt", encoding="utf-8", errors="replace") as f:
        in_table = False
        header = None
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                parts = line.split("\t")
                if header is None:
                    header = parts
                    id_idx = header.index("ID")
                    sym_idx = header.index("Gene symbol")
                else:
                    if len(parts) > max(id_idx, sym_idx):
                        sym = parts[sym_idx].strip()
                        if sym:
                            probe_to_gene[parts[id_idx]] = sym
    print("\n=== GSE29378 Human Paired CA1/CA3 ===")
    print("GPL6947 mapped probes:", len(probe_to_gene))

    # Parse metadata and expression matrix
    meta = {}
    table_lines = []
    in_table = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if s.startswith("!series_matrix_table_end"):
                break
            if not in_table:
                if s.startswith("!Sample_geo_accession\t"):
                    meta["gsm"] = [x.strip('"') for x in s.split("\t")[1:]]
                elif s.startswith("!Sample_title\t"):
                    meta["title"] = [x.strip('"') for x in s.split("\t")[1:]]
                elif s.startswith("!Sample_characteristics_ch1\t"):
                    vals = [x.strip('"') for x in s.split("\t")[1:]]
                    key = vals[0].split(":")[0].strip() if vals else "char"
                    meta[key] = [v.split(":", 1)[1].strip() if ":" in v else v for v in vals]
            else:
                table_lines.append(s)
    expr = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [c.strip('"') for c in expr.columns]
    # Add diagnosis from title
    meta["diagnosis"] = [t.split(" - ")[0].strip() for t in meta["title"]]
    meta_df = pd.DataFrame(meta)
    meta_df.to_csv(os.path.join(RES_DIR, "gse29378_metadata.csv"), index=False)
    print("Expr shape:", expr.shape)
    print("Breakdown Diagnosis x Region x Gender:")
    print(meta_df.groupby(["diagnosis", "regioninhippocampus", "gender"]).size())

    # Map probes to genes (keep max mean probe per gene)
    expr["gene"] = expr.index.map(probe_to_gene)
    expr = expr.dropna(subset=["gene"])
    # split multi-mapped symbols if any
    expr["gene"] = expr["gene"].astype(str).str.split("///").str[0].str.strip()
    expr["mean_val"] = expr.drop(columns=["gene"]).mean(axis=1)
    expr_gene = expr.sort_values("mean_val", ascending=False).drop_duplicates("gene").set_index("gene").drop(columns=["mean_val"])
    print("Gene-level matrix shape:", expr_gene.shape)
    for g in ["FOS", "ARC", "EGR1", "NPAS4", "ESR1", "ESR2", "GPER1", "AR", "GRIN2B", "BDNF", "GRIK4", "WFS1"]:
        print(f"  {g} present: {g in expr_gene.index}")

if __name__ == "__main__":
    explore_allen_connectivity()
    explore_allen_ish()
    explore_gse283483()
    explore_gse29378()
