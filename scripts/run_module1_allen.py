import json
import os
import zlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
import statsmodels.api as sm
import statsmodels.formula.api as smf

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
GRID_DIR = os.path.join(DATA_DIR, "allen_grids")
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"
os.makedirs(RES_DIR, exist_ok=True)

def read_nrrd(path):
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                break
            s = line.decode("ascii", errors="replace").strip()
            if s == "":
                break
            if ":" in s and not s.startswith("#"):
                k, v = s.split(":", 1)
                header[k.strip()] = v.strip()
        raw = f.read()
    if header.get("encoding", "") == "gzip":
        raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
    sizes = [int(x) for x in header["sizes"].split()]
    arr = np.frombuffer(raw, dtype="<u4")
    return arr.reshape(tuple(sizes), order="F")

def read_raw_grid(raw_path, dims):
    return np.fromfile(raw_path, dtype="<f4").reshape(dims, order="F")

def analyze_connectivity():
    with open(os.path.join(DATA_DIR, "allen_ca3_connectivity.json")) as f:
        raw = json.load(f)
    rows = []
    for ds in raw.get("msg", []):
        spec = ds.get("specimen") or {}
        donor = spec.get("donor") or {}
        injs = spec.get("injections") or []
        prim_structs = [inj.get("primary_injection_structure_id") for inj in injs]
        u_map = {(u.get("structure_id"), u.get("hemisphere_id"), u.get("is_injection")): u
                 for u in (ds.get("projection_structure_unionizes") or [])}
        ca1_i = u_map.get((382, 2, False), {})
        ca1_c = u_map.get((382, 1, False), {})
        ca3_inj = u_map.get((463, 2, True), {})
        inj_d = ca3_inj.get("projection_density")
        ipsi_d = ca1_i.get("projection_density")
        contra_d = ca1_c.get("projection_density")
        rows.append({
            "ds_id": ds.get("id"),
            "sex": donor.get("sex"),
            "strain": donor.get("strain"),
            "donor_name": donor.get("name"),
            "weight_g": donor.get("weight_grams"),
            "is_primary_ca3": 463 in prim_structs,
            "is_wt": str(donor.get("name", "")).startswith("378-"),
            "is_grik4": "Grik4" in str(donor.get("name", "")),
            "ca3_inj_density": inj_d,
            "ca3_inj_vol": ca3_inj.get("projection_volume"),
            "ca1_ipsi_density": ipsi_d,
            "ca1_ipsi_intensity": ca1_i.get("projection_intensity"),
            "ca1_contra_density": contra_d,
            "ca1_contra_intensity": ca1_c.get("projection_intensity"),
            "norm_ipsi_eff": (ipsi_d / inj_d) if (ipsi_d is not None and inj_d and inj_d > 0) else np.nan,
            "norm_contra_eff": (contra_d / inj_d) if (contra_d is not None and inj_d and inj_d > 0) else np.nan,
            "laterality_idx": ((ipsi_d - contra_d) / (ipsi_d + contra_d)) if (ipsi_d is not None and contra_d is not None and (ipsi_d + contra_d) > 0) else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "m1_connectivity_all.csv"), index=False)

    print("=== MODULE 1A: Allen Connectivity CA3->CA1 by Sex ===")
    for label, sub in [("All CA3-involved (n=84)", df), ("Primary CA3 (n=29)", df[df["is_primary_ca3"]])]:
        print(f"\nSubset: {label}")
        for col in ["ca1_ipsi_density", "ca1_contra_density", "norm_ipsi_eff", "norm_contra_eff", "laterality_idx"]:
            m = sub[sub["sex"] == "M"][col].dropna()
            f = sub[sub["sex"] == "F"][col].dropna()
            if len(m) >= 3 and len(f) >= 3:
                _, p = mannwhitneyu(m, f)
                print(f"  {col:20s}: M(n={len(m)}, med={m.median():.4f}, mean={m.mean():.4f}) vs F(n={len(f)}, med={f.median():.4f}, mean={f.mean():.4f}) | MW p={p:.4f}")
        # Regression adjusting for injection density
        sub_reg = sub.dropna(subset=["ca1_ipsi_density", "ca3_inj_density", "sex"]).copy()
        if len(sub_reg) >= 10:
            mod = smf.ols("ca1_ipsi_density ~ C(sex) + ca3_inj_density", data=sub_reg).fit()
            print(f"  OLS (ca1_ipsi ~ sex + inj_dens): sex[T.M] coef={mod.params.get('C(sex)[T.M]', np.nan):.4f}, p={mod.pvalues.get('C(sex)[T.M]', np.nan):.4f}, R2={mod.rsquared:.3f}")
    grik4 = df[df["is_grik4"]]
    print("\nGrik4-Cre CA3-specific experiments:")
    print(grik4[["ds_id", "sex", "ca3_inj_density", "ca1_ipsi_density", "ca1_contra_density", "norm_ipsi_eff", "laterality_idx"]].to_string(index=False))

def analyze_3d_spatial_coupling():
    print("\n=== MODULE 1B: Native 200um 3D Voxel Spatial Coupling inside CA1 & CA3 ===")
    annot_100 = read_nrrd(os.path.join(GRID_DIR, "annotation_100.nrrd")) # (132, 80, 114)
    # Note: 114 LR axis -> left hemisphere < 57, right hemisphere >= 57 (Allen injections are in Right hemisphere, index >= 57)
    # Build 200um native masks (67, 41, 58) by checking 2x2x2 blocks in 100um
    # ISH voxel (ix, iy, iz) spans 100um indices [2*ix : 2*ix+2, 2*iy : 2*iy+2, 2*iz : 2*iz+2]
    ca1_frac_r = np.zeros((67, 41, 58))
    ca1_frac_l = np.zeros((67, 41, 58))
    ca3_frac_r = np.zeros((67, 41, 58))

    # Connectivity 100um grids downsampled to 200um
    conn_files = {
        "Conn_F_Grik4_1": "conn_F_Grik4_177606858_density.raw",
        "Conn_F_Grik4_2": "conn_F_Grik4_177780284_density.raw",
        "Conn_M_Grik4_1": "conn_M_Grik4_179643824_density.raw",
        "Conn_M_Grik4_2": "conn_M_Grik4_178382220_density.raw",
        "Conn_M_WT_1": "conn_M_WT_113935285_density.raw",
        "Conn_M_WT_2": "conn_M_WT_114429338_density.raw",
    }
    conn_100 = {k: read_raw_grid(os.path.join(GRID_DIR, v), (132, 80, 114)) for k, v in conn_files.items()}
    conn_200 = {k: np.full((67, 41, 58), np.nan) for k in conn_files}

    for ix in range(66):
        for iy in range(40):
            for iz in range(57):
                blk = annot_100[2*ix:2*ix+2, 2*iy:2*iy+2, 2*iz:2*iz+2]
                if iz >= 28: # Right hemisphere (ipsilateral to Allen injection; midpoint ~57 -> iz~28.5)
                    ca1_frac_r[ix, iy, iz] = np.mean(blk == 382)
                    ca3_frac_r[ix, iy, iz] = np.mean(blk == 463)
                else:
                    ca1_frac_l[ix, iy, iz] = np.mean(blk == 382)
                for k, arr in conn_100.items():
                    sub = arr[2*ix:2*ix+2, 2*iy:2*iy+2, 2*iz:2*iz+2]
                    valid = sub[sub >= 0]
                    if len(valid) > 0:
                        conn_200[k][ix, iy, iz] = np.mean(valid)

    ca1_r_mask = ca1_frac_r >= 0.5
    ca1_l_mask = ca1_frac_l >= 0.5
    ca3_r_mask = ca3_frac_r >= 0.5
    print(f"Native 200um voxels: Right-CA1={ca1_r_mask.sum()}, Left-CA1={ca1_l_mask.sum()}, Right-CA3={ca3_r_mask.sum()}")

    # Composite connectivity maps
    conn_F_grik4 = np.nanmean([conn_200["Conn_F_Grik4_1"], conn_200["Conn_F_Grik4_2"]], axis=0)
    conn_M_grik4 = np.nanmean([conn_200["Conn_M_Grik4_1"], conn_200["Conn_M_Grik4_2"]], axis=0)
    conn_M_wt = np.nanmean([conn_200["Conn_M_WT_1"], conn_200["Conn_M_WT_2"]], axis=0)

    # Load all ISH 200um grids
    ish_files = sorted([f for f in os.listdir(GRID_DIR) if f.startswith("ish_") and f.endswith("_energy.raw")])
    ish_200 = {}
    for fname in ish_files:
        parts = fname.split("_")
        gene, ds_id = parts[1], parts[2]
        arr = read_raw_grid(os.path.join(GRID_DIR, fname), (67, 41, 58))
        arr = np.where(arr >= 0, arr, np.nan)
        ish_200.setdefault(gene, []).append((ds_id, arr))

    # Average replicates per gene (and track individual Fos replicates)
    gene_maps = {}
    for g, items in ish_200.items():
        if len(items) == 1:
            gene_maps[g] = items[0][1]
        else:
            gene_maps[g] = np.nanmean([x[1] for x in items], axis=0)
            for ds_id, arr in items:
                gene_maps[f"{g}_ds{ds_id}"] = arr

    # Compute spatial correlations within Right-CA1 (ipsilateral) and Left-CA1 (contralateral)
    # Also compute partial correlation controlling for AP (ix), DV (iy), ML (iz) coordinates!
    coords_grid = np.meshgrid(np.arange(67), np.arange(41), np.arange(58), indexing="ij")
    ap_all, dv_all, ml_all = coords_grid

    spatial_rows = []
    for region_name, mask in [("CA1_ipsi_R", ca1_r_mask), ("CA1_contra_L", ca1_l_mask)]:
        ap = ap_all[mask]
        dv = dv_all[mask]
        ml = ml_all[mask]
        X_coord = sm.add_constant(np.column_stack([ap, dv, ml]))
        for cname, cmap in [("Conn_F_Grik4", conn_F_grik4), ("Conn_M_Grik4", conn_M_grik4), ("Conn_M_WT", conn_M_wt)]:
            c_vec = cmap[mask]
            for gname, gmap in sorted(gene_maps.items()):
                g_vec = gmap[mask]
                valid = np.isfinite(c_vec) & np.isfinite(g_vec)
                if valid.sum() < 50:
                    continue
                cv = np.log1p(c_vec[valid])
                gv = np.log1p(g_vec[valid])
                r_spear, p_spear = spearmanr(c_vec[valid], g_vec[valid])
                r_pear, p_pear = pearsonr(cv, gv)
                # Partial correlation controlling for AP, DV, ML
                Xc = X_coord[valid]
                res_c = sm.OLS(cv, Xc).fit().resid
                res_g = sm.OLS(gv, Xc).fit().resid
                r_part, p_part = pearsonr(res_c, res_g)
                # Also correlation with DV axis (ventral = larger iy)
                r_dv, _ = spearmanr(dv[valid], g_vec[valid])
                spatial_rows.append({
                    "region": region_name,
                    "conn_map": cname,
                    "gene": gname,
                    "n_voxels": int(valid.sum()),
                    "spearman_r": r_spear,
                    "spearman_p": p_spear,
                    "pearson_log_r": r_pear,
                    "partial_r_coord": r_part,
                    "partial_p_coord": p_part,
                    "gene_dv_grad_r": r_dv,
                })
    sdf = pd.DataFrame(spatial_rows)
    sdf.to_csv(os.path.join(RES_DIR, "m1_3d_spatial_coupling_ca1.csv"), index=False)

    print("\nTop CA1 Ipsilateral (Right) Spatial Correlations with CA3 Grik4-Cre Projections:")
    sub_ipsi = sdf[(sdf["region"] == "CA1_ipsi_R") & (sdf["conn_map"] == "Conn_F_Grik4") & (~sdf["gene"].str.contains("_ds"))]
    print(sub_ipsi.sort_values("spearman_r", ascending=False)[["gene", "n_voxels", "spearman_r", "spearman_p", "partial_r_coord", "partial_p_coord", "gene_dv_grad_r"]].to_string(index=False))

    print("\nFos Replicate Consistency (Ipsi CA1 vs F_Grik4 & M_Grik4):")
    fos_sub = sdf[(sdf["region"] == "CA1_ipsi_R") & (sdf["gene"].str.startswith("Fos")) & (sdf["conn_map"].isin(["Conn_F_Grik4", "Conn_M_Grik4", "Conn_M_WT"]))]
    print(fos_sub[["conn_map", "gene", "n_voxels", "spearman_r", "spearman_p", "partial_r_coord", "partial_p_coord"]].to_string(index=False))

    # Also save voxel-level table for CA1_ipsi_R for key genes (for plotting!)
    v_df = pd.DataFrame({
        "ap": ap_all[ca1_r_mask],
        "dv": dv_all[ca1_r_mask],
        "ml": ml_all[ca1_r_mask],
        "conn_F_Grik4": conn_F_grik4[ca1_r_mask],
        "conn_M_Grik4": conn_M_grik4[ca1_r_mask],
        "conn_M_WT": conn_M_wt[ca1_r_mask],
    })
    for g in ["Fos", "Arc", "Egr1", "Nr4a1", "Homer1", "Ar", "Esr1", "Esr2", "Wfs1", "Bdnf", "Grin2b"]:
        if g in gene_maps:
            v_df[g] = gene_maps[g][ca1_r_mask]
    v_df.to_csv(os.path.join(RES_DIR, "m1_ca1_ipsi_voxels.csv"), index=False)

if __name__ == "__main__":
    analyze_connectivity()
    analyze_3d_spatial_coupling()
