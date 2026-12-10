import gzip
import io
import json
import os
import zlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, norm, shapiro, ttest_ind
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.stattools import durbin_watson

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
GRID_DIR = os.path.join(DATA_DIR, "allen_grids")
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"

rng = np.random.default_rng(42)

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
    return np.frombuffer(raw, dtype="<u4").reshape(tuple(sizes), order="F")

def read_raw_grid(raw_path, dims):
    return np.fromfile(raw_path, dtype="<f4").reshape(dims, order="F")

# ==============================================================================
# MODULE 1 RE-ANALYSIS: Allen Connectivity Power + Normalized Vol + Moran's I + Spatial Block Bootstrap
# ==============================================================================
def reanalyze_module1():
    print("=================================================================")
    print("MODULE 1 RE-ANALYSIS: Connectivity Effect Size/Power & Spatial Autocorrelation")
    print("=================================================================")
    with open(os.path.join(DATA_DIR, "allen_ca3_connectivity.json")) as f:
        raw = json.load(f)

    rows = []
    for ds in raw.get("msg", []):
        spec = ds.get("specimen") or {}
        donor = spec.get("donor") or {}
        injs = spec.get("injections") or []
        prim_structs = [inj.get("primary_injection_structure_id") for inj in injs]
        # Total injection volume from injection structures or unionizes
        u_map = {(u.get("structure_id"), u.get("hemisphere_id"), u.get("is_injection")): u
                 for u in (ds.get("projection_structure_unionizes") or [])}
        ca1_i = u_map.get((382, 2, False), {})
        ca1_c = u_map.get((382, 1, False), {})
        ca3_inj = u_map.get((463, 2, True), {})
        # Injection volume: sum of all is_injection=True hemisphere 3 unionizes or CA3 inj vol
        inj_vols = [u.get("projection_volume", 0.0) for u in (ds.get("projection_structure_unionizes") or [])
                    if u.get("is_injection") and u.get("hemisphere_id") == 3]
        ca3_inj_vol = ca3_inj.get("projection_volume")
        ca1_ipsi_vol = ca1_i.get("projection_volume")
        norm_proj_vol = (ca1_ipsi_vol / ca3_inj_vol) if (ca1_ipsi_vol is not None and ca3_inj_vol and ca3_inj_vol > 0) else np.nan
        rows.append({
            "ds_id": ds.get("id"),
            "specimen_id": spec.get("id"),
            "donor_id": donor.get("id"),
            "donor_name": donor.get("name"),
            "sex": donor.get("sex"),
            "strain": donor.get("strain"),
            "is_primary_ca3": 463 in prim_structs,
            "is_grik4": "Grik4" in str(donor.get("name", "")),
            "ca3_inj_density": ca3_inj.get("projection_density"),
            "ca3_inj_vol": ca3_inj_vol,
            "ca1_ipsi_density": ca1_i.get("projection_density"),
            "ca1_contra_density": ca1_c.get("projection_density"),
            "ca1_ipsi_vol": ca1_ipsi_vol,
            "norm_proj_vol": norm_proj_vol,
        })
    cdf = pd.DataFrame(rows)
    print(f"Unique donors in all CA3-involved (n={len(cdf)}): {cdf['donor_id'].nunique()}")
    prim = cdf[cdf["is_primary_ca3"]].copy()
    print(f"Unique donors in primary CA3 (n={len(prim)}): {prim['donor_id'].nunique()}")

    def cliffs_delta(x, y):
        x, y = np.asarray(x), np.asarray(y)
        gt = sum(np.sum(xi > y) for xi in x)
        lt = sum(np.sum(xi < y) for xi in x)
        return (gt - lt) / (len(x) * len(y))

    def hedges_g(x, y):
        x, y = np.asarray(x), np.asarray(y)
        nx, ny = len(x), len(y)
        s_pool = np.sqrt(((nx - 1)*np.var(x, ddof=1) + (ny - 1)*np.var(y, ddof=1)) / (nx + ny - 2))
        d = (np.mean(x) - np.mean(y)) / s_pool
        j = 1 - 3 / (4*(nx + ny) - 9)
        return d * j

    def boot_diff_ci(x, y, n_boot=2000):
        diffs = []
        for _ in range(n_boot):
            bx = rng.choice(x, size=len(x), replace=True)
            by = rng.choice(y, size=len(y), replace=True)
            diffs.append(np.median(bx) - np.median(by))
        return np.percentile(diffs, [2.5, 97.5])

    for label, sub in [("Primary CA3 (n=29)", prim), ("All CA3-involved (n=84)", cdf)]:
        print(f"\n--- {label} ---")
        for metric in ["ca1_ipsi_density", "ca1_contra_density", "norm_proj_vol"]:
            m = sub[sub["sex"] == "M"][metric].dropna().values
            f = sub[sub["sex"] == "F"][metric].dropna().values
            _, p = mannwhitneyu(m, f)
            cd = cliffs_delta(f, m)
            hg = hedges_g(f, m)
            ci = boot_diff_ci(f, m)
            print(f"  {metric:20s}: F(n={len(f)}, med={np.median(f):.4f}) vs M(n={len(m)}, med={np.median(m):.4f}) | MW p={p:.4f} | Cliff d={cd:+.3f} | Hedges g={hg:+.3f} | MedDiff(F-M) 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    # Power analysis for n_M=22, n_F=7 at alpha=0.05
    from statsmodels.stats.power import TTestIndPower
    pw = TTestIndPower()
    min_d_80 = pw.solve_power(effect_size=None, nobs1=7, ratio=22/7, alpha=0.05, power=0.80)
    pow_d05 = pw.power(effect_size=0.5, nobs1=7, ratio=22/7, alpha=0.05)
    print(f"Power check (n_F=7, n_M=22, alpha=0.05): min detectable Cohen's d at 80% power = {min_d_80:.3f}; power for medium effect (d=0.5) = {pow_d05:.3f}")

    # Grik4-Cre individual experiments check
    print("\nGrik4-Cre primary CA3 experiments (checking independence & individual Fos voxel correlation):")
    g4 = prim[prim["is_grik4"]][["ds_id", "specimen_id", "donor_id", "donor_name", "sex", "ca3_inj_density", "ca3_inj_vol", "ca1_ipsi_density", "norm_proj_vol"]]
    print(g4.to_string(index=False))

    # Native 200um voxel analysis: Moran's I, individual Grik4-Cre runs, spatial block bootstrap & permutation, within-stratum partial corr
    annot_100 = read_nrrd(os.path.join(GRID_DIR, "annotation_100.nrrd"))
    ca1_frac_r = np.zeros((67, 41, 58))
    conn_files = {
        "F_177606858": "conn_F_Grik4_177606858_density.raw",
        "F_177780284": "conn_F_Grik4_177780284_density.raw",
        "M_179643824": "conn_M_Grik4_179643824_density.raw",
        "M_178382220": "conn_M_Grik4_178382220_density.raw",
    }
    conn_100 = {k: read_raw_grid(os.path.join(GRID_DIR, v), (132, 80, 114)) for k, v in conn_files.items()}
    conn_200 = {k: np.full((67, 41, 58), np.nan) for k in conn_files}
    for ix in range(66):
        for iy in range(40):
            for iz in range(57):
                if iz >= 28:
                    blk = annot_100[2*ix:2*ix+2, 2*iy:2*iy+2, 2*iz:2*iz+2]
                    ca1_frac_r[ix, iy, iz] = np.mean(blk == 382)
                for k, arr in conn_100.items():
                    sub = arr[2*ix:2*ix+2, 2*iy:2*iy+2, 2*iz:2*iz+2]
                    val = sub[sub >= 0]
                    if len(val) > 0:
                        conn_200[k][ix, iy, iz] = np.mean(val)

    ca1_mask = ca1_frac_r >= 0.5
    coords_grid = np.meshgrid(np.arange(67), np.arange(41), np.arange(58), indexing="ij")
    ap = coords_grid[0][ca1_mask]
    dv = coords_grid[1][ca1_mask]
    ml = coords_grid[2][ca1_mask]
    vox_coords = list(zip(ap, dv, ml))
    coord_to_idx = {c: i for i, c in enumerate(vox_coords)}

    # Build 6-neighbor adjacency list for Moran's I on CA1 voxels
    N = len(vox_coords)
    neighbors = [[] for _ in range(N)]
    for i, (x, y, z) in enumerate(vox_coords):
        for dx, dy, dz in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
            j = coord_to_idx.get((x+dx, y+dy, z+dz))
            if j is not None:
                neighbors[i].append(j)

    def morans_i(vals, sub_indices=None):
        if sub_indices is None:
            sub_indices = np.arange(N)
        idx_map = {orig: new for new, orig in enumerate(sub_indices)}
        v = np.asarray([vals[i] for i in sub_indices], dtype=float)
        valid = np.isfinite(v)
        if valid.sum() < 10:
            return np.nan
        mean_v = np.nanmean(v)
        z = np.where(valid, v - mean_v, 0.0)
        W = 0.0
        num = 0.0
        for orig_i in sub_indices:
            ni = idx_map[orig_i]
            if not valid[ni]:
                continue
            for orig_j in neighbors[orig_i]:
                nj = idx_map.get(orig_j)
                if nj is not None and valid[nj]:
                    num += z[ni] * z[nj]
                    W += 1.0
        den = np.sum(z[valid]**2)
        if W == 0 or den == 0:
            return np.nan
        return (valid.sum() / W) * (num / den)

    # Load Fos (3 replicates average), Esr1, Ar, Wfs1, Homer1, Egr1, Arc, Bdnf
    ish_files = sorted([f for f in os.listdir(GRID_DIR) if f.startswith("ish_") and f.endswith("_energy.raw")])
    ish_200 = {}
    for fname in ish_files:
        parts = fname.split("_")
        gene = parts[1]
        arr = read_raw_grid(os.path.join(GRID_DIR, fname), (67, 41, 58))
        arr = np.where(arr >= 0, arr, np.nan)
        ish_200.setdefault(gene, []).append(arr)
    gene_vecs = {g: np.nanmean([a[ca1_mask] for a in arrs], axis=0) for g, arrs in ish_200.items()}

    conn_F_avg = np.nanmean([conn_200["F_177606858"][ca1_mask], conn_200["F_177780284"][ca1_mask]], axis=0)
    conn_M_avg = np.nanmean([conn_200["M_179643824"][ca1_mask], conn_200["M_178382220"][ca1_mask]], axis=0)

    dv_med = np.median(dv)
    dorsal_idx = np.where(dv <= dv_med)[0]
    ventral_idx = np.where(dv > dv_med)[0]

    print("\n--- Moran's I Spatial Autocorrelation (Native 200um CA1 voxels) ---")
    for name, vec in [("Conn_F_Grik4", conn_F_avg), ("Conn_M_Grik4", conn_M_avg), ("Fos", gene_vecs["Fos"]), ("Wfs1", gene_vecs["Wfs1"]), ("Ar", gene_vecs["Ar"]), ("Esr1", gene_vecs["Esr1"])]:
        mi_all = morans_i(vec)
        mi_dor = morans_i(vec, dorsal_idx)
        mi_ven = morans_i(vec, ventral_idx)
        print(f"  {name:14s}: Moran's I All={mi_all:.3f} | Dorsal={mi_dor:.3f} | Ventral={mi_ven:.3f}")

    # Individual Grik4-Cre consistency
    print("\n--- Individual Grik4-Cre Experiments vs Fos & Esr1 in CA1 ---")
    for k, vec in [(k, conn_200[k][ca1_mask]) for k in conn_files]:
        rf, pf = spearmanr(vec, gene_vecs["Fos"])
        val_e = np.isfinite(gene_vecs["Esr1"])
        re, pe = spearmanr(vec[val_e], gene_vecs["Esr1"][val_e])
        # Partial controlling for AP/DV/ML
        X = sm.add_constant(np.column_stack([ap, dv, ml]))
        res_c = sm.OLS(np.log1p(vec), X).fit().resid
        res_f = sm.OLS(np.log1p(gene_vecs["Fos"]), X).fit().resid
        rp, pp = pearsonr(res_c, res_f)
        print(f"  {k}: Fos rho={rf:.3f} (partial r={rp:.3f}, p={pp:.3g}) | Esr1 rho={re:.3f}")

    # Spatial block ID (400um blocks: integer division by 2 along AP, DV, ML -> 2x2x2 voxel blocks, or 600um //3 blocks!)
    # Use 600um blocks (// 3 along each axis) so blocks are ~600um wide, preserving spatial correlation structure
    block_ids = np.array([(x//3)*10000 + (y//3)*100 + (z//3) for x, y, z in vox_coords])
    print(f"\nSpatial block size (600um cubes, 3x3x3 voxels): unique blocks in CA1={len(np.unique(block_ids))}")

    def spatial_block_analysis(c_vec, g_vec, sub_idx, n_perm=2000):
        c_sub = c_vec[sub_idx]
        g_sub = g_vec[sub_idx]
        ap_s, dv_s, ml_s = ap[sub_idx], dv[sub_idx], ml[sub_idx]
        blk_s = block_ids[sub_idx]
        valid = np.isfinite(c_sub) & np.isfinite(g_sub)
        c_sub, g_sub = c_sub[valid], g_sub[valid]
        ap_s, dv_s, ml_s, blk_s = ap_s[valid], dv_s[valid], ml_s[valid], blk_s[valid]

        rho_obs, p_naive = spearmanr(c_sub, g_sub)
        # Residual DV gradient inside stratum
        r_dv_g, p_dv_g = spearmanr(dv_s, g_sub)
        r_dv_c, p_dv_c = spearmanr(dv_s, c_sub)
        # Coordinate-adjusted partial r inside stratum
        X = sm.add_constant(np.column_stack([ap_s, dv_s, ml_s]))
        rc = sm.OLS(np.log1p(c_sub), X).fit().resid
        rg = sm.OLS(np.log1p(g_sub), X).fit().resid
        r_part, p_part_naive = pearsonr(rc, rg)

        # Block-level aggregation (each 600um block = 1 mean observation -> eliminates fine-scale autocorrelation!)
        bdf = pd.DataFrame({"blk": blk_s, "c": c_sub, "g": g_sub, "rc": rc, "rg": rg}).groupby("blk").mean()
        rho_blk, p_blk = spearmanr(bdf["c"], bdf["g"])
        r_part_blk, p_part_blk = pearsonr(bdf["rc"], bdf["rg"])

        # Spatial block bootstrap (resample blocks with replacement) -> 95% CI for Spearman rho & partial r
        ublks = bdf.index.values
        blk_groups = {b: np.where(blk_s == b)[0] for b in ublks}
        boot_rhos, boot_parts = [], []
        for _ in range(n_perm):
            sampled = rng.choice(ublks, size=len(ublks), replace=True)
            idx_b = np.concatenate([blk_groups[b] for b in sampled])
            boot_rhos.append(spearmanr(c_sub[idx_b], g_sub[idx_b])[0])
            boot_parts.append(pearsonr(rc[idx_b], rg[idx_b])[0])
        ci_rho = np.percentile(boot_rhos, [2.5, 97.5])
        ci_part = np.percentile(boot_parts, [2.5, 97.5])

        # Spatial block permutation p-value: permute block assignments of gene residuals across blocks of similar size or permute block-means!
        perm_rhos = []
        perm_parts = []
        bc_arr = bdf["c"].values
        bg_arr = bdf["g"].values
        brc_arr = bdf["rc"].values
        brg_arr = bdf["rg"].values
        for _ in range(n_perm):
            perm_rhos.append(spearmanr(bc_arr, rng.permutation(bg_arr))[0])
            perm_parts.append(pearsonr(brc_arr, rng.permutation(brg_arr))[0])
        p_perm_blk = (np.sum(np.abs(perm_rhos) >= abs(rho_blk)) + 1) / (n_perm + 1)
        p_perm_part_blk = (np.sum(np.abs(perm_parts) >= abs(r_part_blk)) + 1) / (n_perm + 1)

        return {
            "n_voxels": len(c_sub), "n_blocks": len(ublks),
            "rho_voxel": rho_obs, "ci_rho_lo": ci_rho[0], "ci_rho_hi": ci_rho[1],
            "rho_block600": rho_blk, "p_perm_block": p_perm_blk,
            "r_part_voxel": r_part, "ci_part_lo": ci_part[0], "ci_part_hi": ci_part[1],
            "r_part_block600": r_part_blk, "p_perm_part_block": p_perm_part_blk,
            "resid_dv_gene_r": r_dv_g, "resid_dv_conn_r": r_dv_c,
        }

    sp_rows = []
    for st_name, s_idx in [("All_CA1", np.arange(N)), ("Dorsal_CA1", dorsal_idx), ("Ventral_CA1", ventral_idx)]:
        for g in ["Fos", "Wfs1", "Homer1", "Egr1", "Bdnf", "Ar", "Esr1"]:
            res = spatial_block_analysis(conn_F_avg, gene_vecs[g], s_idx)
            res["stratum"] = st_name
            res["gene"] = g
            sp_rows.append(res)
    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(os.path.join(RES_DIR, "rev_m1_spatial_block_rigor.csv"), index=False)
    print("\n--- Spatial Block Bootstrap (95% CI) & 600um Block Permutation Results (Conn_F_Grik4) ---")
    cols_show = ["stratum", "gene", "n_voxels", "n_blocks", "rho_voxel", "ci_rho_lo", "ci_rho_hi", "p_perm_block", "r_part_voxel", "ci_part_lo", "ci_part_hi", "p_perm_part_block", "resid_dv_gene_r", "resid_dv_conn_r"]
    print(sp_df[cols_show].round(4).to_string(index=False))

# ==============================================================================
# MODULE 2 RE-ANALYSIS: Exact Timepoints, Region x Time Interaction, Bootstrap AUC, ODE Diagnostics & LOOCV
# ==============================================================================
def reanalyze_module2():
    print("\n=================================================================")
    print("MODULE 2 RE-ANALYSIS: GSE283483 Exact Timepoints, Region x Time, Bootstrap ODE & LOOCV")
    print("=================================================================")
    # Check exact sample treatment strings in series_matrix
    with gzip.open(os.path.join(DATA_DIR, "GSE283483_series_matrix.txt.gz"), "rt", encoding="utf-8", errors="replace") as f:
        titles, treats = [], []
        for line in f:
            if line.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t") and "treatment:" in line:
                treats = [x.strip('"').replace("treatment: ", "") for x in line.rstrip("\r\n").split("\t")[1:]]
    print("Series matrix unique treatments (total=12):")
    t_map = {}
    for ti, tr in zip(titles, treats):
        pref = "_".join(ti.split("_")[:2])
        t_map.setdefault(tr, set()).add(pref)
    for k, v in t_map.items():
        print(f"  '{k}' -> {sorted(list(v))[:6]}")

    cnt_path = os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz")
    df = pd.read_csv(cnt_path, sep="\t")
    sample_cols = [c for c in df.columns if c.startswith("CA1_") or c.startswith("CA3_")]
    print("\nUnique tp tokens in count matrix for CA1/CA3:", sorted(set(c.split("_")[1] for c in sample_cols)))
    df_sub = df[["gene.name"] + sample_cols].dropna(subset=["gene.name"]).groupby("gene.name")[sample_cols].sum()
    log_cpm = np.log2(df_sub.div(df_sub.sum(axis=0), axis=1) * 1e6 + 1.0)

    tp_hours = {"HC": 0.0, "0.25h": 0.25, "0.5h": 0.5, "1h": 1.0, "1.5h": 1.5, "2h": 2.0, "4h": 4.0, "6h": 6.0, "8h": 8.0, "18h": 18.0, "24h": 24.0}
    meta = pd.DataFrame([{"sample": c, "region": c.split("_")[0], "tp": c.split("_")[1], "hours": tp_hours[c.split("_")[1]]} for c in sample_cols])
    print("Sample counts per Region x Timepoint:")
    print(meta.groupby(["region", "hours"]).size().unstack())

    panel = ["Fos", "Fosb", "Fosl2", "Arc", "Egr1", "Egr2", "Npas4", "Nr4a1", "Homer1", "Jun", "Junb",
             "Ar", "Esr1", "Gper1", "Pgr", "Oxtr", "Bdnf", "Ntrk2", "Grin2a", "Grin2b", "Gria1", "Gria2", "Camk2a", "Dlg4", "Grik4", "Wfs1", "Bok"]

    # 1. Formal Region x Time interaction test (ANOVA Type II / F-test on Interaction)
    rxt_rows = []
    for g in panel:
        d = meta.copy()
        d["expr"] = log_cpm.loc[g, d["sample"]].values
        mod_full = smf.ols("expr ~ C(region) * C(tp)", data=d).fit()
        mod_add = smf.ols("expr ~ C(region) + C(tp)", data=d).fit()
        f_stat, p_int, df_diff = mod_full.compare_f_test(mod_add)
        # Also test simple Region main effect & Time main effect
        aov = sm.stats.anova_lm(mod_full, typ=2)
        # AUC 0-24h (positive net, signed net) and 0-8h with bootstrap 95% CI
        def calc_aucs(reg, n_boot=1000):
            sub_m = d[d["region"] == reg]
            tp_list = sorted(sub_m["hours"].unique())
            groups = {h: sub_m[sub_m["hours"] == h]["expr"].values for h in tp_list}
            # observed
            means = np.array([np.mean(groups[h]) for h in tp_list])
            fc = means - means[0]
            auc_pos_24 = np.trapezoid(np.maximum(fc, 0), tp_list)
            auc_signed_24 = np.trapezoid(fc, tp_list)
            m8 = np.array(tp_list) <= 8.0
            auc_pos_8 = np.trapezoid(np.maximum(fc[m8], 0), np.array(tp_list)[m8])
            # bootstrap
            b_pos24, b_sig24 = [], []
            for _ in range(n_boot):
                bm = np.array([np.mean(rng.choice(groups[h], size=len(groups[h]), replace=True)) for h in tp_list])
                bfc = bm - bm[0]
                b_pos24.append(np.trapezoid(np.maximum(bfc, 0), tp_list))
                b_sig24.append(np.trapezoid(bfc, tp_list))
            return auc_pos_24, np.percentile(b_pos24, [2.5, 97.5]), auc_signed_24, np.percentile(b_sig24, [2.5, 97.5]), auc_pos_8, float(np.max(fc))

        a3_p24, ci3_p24, a3_s24, ci3_s24, a3_p8, pk3 = calc_aucs("CA3", n_boot=500)
        a1_p24, ci1_p24, a1_s24, ci1_s24, a1_p8, pk1 = calc_aucs("CA1", n_boot=500)
        rxt_rows.append({
            "gene": g,
            "F_region": aov.loc["C(region)", "F"], "p_region": aov.loc["C(region)", "PR(>F)"],
            "F_time": aov.loc["C(tp)", "F"], "p_time": aov.loc["C(tp)", "PR(>F)"],
            "F_reg_x_time": f_stat, "p_reg_x_time": p_int,
            "CA3_peak_fc": pk3, "CA1_peak_fc": pk1,
            "CA3_posAUC24": a3_p24, "CA3_posAUC24_lo": ci3_p24[0], "CA3_posAUC24_hi": ci3_p24[1],
            "CA1_posAUC24": a1_p24, "CA1_posAUC24_lo": ci1_p24[0], "CA1_posAUC24_hi": ci1_p24[1],
            "CA3_sigAUC24": a3_s24, "CA1_sigAUC24": a1_s24,
            "CA3_posAUC8": a3_p8, "CA1_posAUC8": a1_p8,
        })
    rdf = pd.DataFrame(rxt_rows)
    _, rdf["fdr_reg_x_time"], _, _ = multipletests(rdf["p_reg_x_time"], method="fdr_bh")
    rdf.to_csv(os.path.join(RES_DIR, "rev_m2_region_x_time_and_auc.csv"), index=False)
    print("\n--- Region x Time Interaction & Bootstrap AUCs (Key IEGs/Receptors) ---")
    show_g = ["Fos", "Fosb", "Arc", "Egr1", "Egr2", "Npas4", "Nr4a1", "Homer1", "Bdnf", "Ar", "Oxtr"]
    print(rdf[rdf["gene"].isin(show_g)][["gene", "F_reg_x_time", "p_reg_x_time", "fdr_reg_x_time", "CA3_posAUC24", "CA1_posAUC24", "CA1_posAUC24_lo", "CA1_posAUC24_hi", "CA3_sigAUC24", "CA1_sigAUC24"]].round(4).to_string(index=False))

    # 2. Interaction test for Fos-Bdnf difference (Bdnf ~ Fos * Region + C(tp))
    d_fb = meta.copy()
    d_fb["Fos"] = log_cpm.loc["Fos", d_fb["sample"]].values
    d_fb["Bdnf"] = log_cpm.loc["Bdnf", d_fb["sample"]].values
    m_fb = smf.ols("Bdnf ~ Fos * C(region) + C(tp)", data=d_fb).fit()
    m_fb_no_tp = smf.ols("Bdnf ~ Fos * C(region)", data=d_fb).fit()
    print(f"\nFos x Region -> Bdnf interaction (without tp adj): beta={m_fb_no_tp.params['Fos:C(region)[T.CA3]']:.4f}, p={m_fb_no_tp.pvalues['Fos:C(region)[T.CA3]']:.4f}")
    print(f"Fos x Region -> Bdnf interaction (with C(tp) adj): beta={m_fb.params['Fos:C(region)[T.CA3]']:.4f}, p={m_fb.pvalues['Fos:C(region)[T.CA3]']:.4f}")

    # 3. ODE Diagnostics: Residuals, LOOCV, Multi-start stability, Bootstrap parameter 95% CIs
    print("\n--- Exploratory ODE Model Diagnostics, LOOCV, & Bootstrap 95% CI ---")
    ode_diag = []
    for g in ["Fos", "Arc", "Homer1", "Nr4a1", "Npas4"]:
        d = meta.copy()
        d["expr"] = log_cpm.loc[g, d["sample"]].values
        t_obs = np.array(sorted(d["hours"].unique()))
        t_fine = np.arange(0.0, 24.0 + 1e-9, 0.05)
        obs_idx = [int(round(t / 0.05)) for t in t_obs]

        def fit_ode(y3, y1, coupled=True, omit_idx=None):
            y3_fine = np.interp(t_fine, t_obs, y3)
            fit_mask = np.ones(len(t_obs), dtype=bool)
            if omit_idx is not None:
                fit_mask[omit_idx] = False
            def sim(params):
                b1, k1, tau_u = np.exp(params[0]), np.exp(params[1]), np.exp(params[2])
                alpha = np.exp(params[3]) if coupled else 0.0
                y = np.zeros_like(t_fine)
                for i in range(1, len(t_fine)):
                    u = np.exp(-t_fine[i-1] / tau_u)
                    y[i] = y[i-1] + 0.05 * (b1 * u + alpha * y3_fine[i-1] - k1 * y[i-1])
                return y[obs_idx]
            def loss(params):
                p = sim(params)
                return float(np.sum((p[fit_mask] - y1[fit_mask])**2))
            starts = [[-0.5, -0.3, -0.5, -2.0], [0.5, 0.0, 0.0, 0.0], [1.5, 0.5, -0.5, 1.0]] if coupled else [[0.5, -0.3, -0.5], [1.0, 0.2, 0.0]]
            best = None
            all_rss = []
            for s in starts:
                res = minimize(loss, x0=s, method="Nelder-Mead", options={"maxiter": 6000})
                all_rss.append(res.fun)
                if best is None or res.fun < best.fun:
                    best = res
            pred = sim(best.x)
            return best, pred, all_rss

        y3_mean = np.array([d[(d["region"]=="CA3") & (d["hours"]==h)]["expr"].mean() for h in t_obs])
        y3_mean = y3_mean - y3_mean[0]
        y1_mean = np.array([d[(d["region"]=="CA1") & (d["hours"]==h)]["expr"].mean() for h in t_obs])
        y1_mean = y1_mean - y1_mean[0]

        res0, pred0, _ = fit_ode(y3_mean, y1_mean, coupled=False)
        res1, pred1, rss_starts = fit_ode(y3_mean, y1_mean, coupled=True)
        resid0 = y1_mean - pred0
        resid1 = y1_mean - pred1
        _, p_shap0 = shapiro(resid0)
        _, p_shap1 = shapiro(resid1)
        dw0, dw1 = durbin_watson(resid0), durbin_watson(resid1)
        rmse0, rmse1 = np.sqrt(np.mean(resid0**2)), np.sqrt(np.mean(resid1**2))

        # Leave-one-timepoint-out CV (for interior/post-HC points k=1..10)
        loocv_err0, loocv_err1 = [], []
        for k in range(1, len(t_obs)):
            _, p0_k, _ = fit_ode(y3_mean, y1_mean, coupled=False, omit_idx=k)
            _, p1_k, _ = fit_ode(y3_mean, y1_mean, coupled=True, omit_idx=k)
            loocv_err0.append((y1_mean[k] - p0_k[k])**2)
            loocv_err1.append((y1_mean[k] - p1_k[k])**2)
        loocv_rmse0 = np.sqrt(np.mean(loocv_err0))
        loocv_rmse1 = np.sqrt(np.mean(loocv_err1))
        ss_tot_cv = np.sum((y1_mean[1:] - np.mean(y1_mean[1:]))**2)
        loocv_r2_0 = 1 - np.sum(loocv_err0) / ss_tot_cv
        loocv_r2_1 = 1 - np.sum(loocv_err1) / ss_tot_cv

        # Bootstrap alpha and delta_AIC by resampling biological replicates at each timepoint
        g3 = {h: d[(d["region"]=="CA3") & (d["hours"]==h)]["expr"].values for h in t_obs}
        g1 = {h: d[(d["region"]=="CA1") & (d["hours"]==h)]["expr"].values for h in t_obs}
        b_alphas, b_daics = [], []
        for _ in range(100):
            by3 = np.array([np.mean(rng.choice(g3[h], size=len(g3[h]), replace=True)) for h in t_obs]); by3 -= by3[0]
            by1 = np.array([np.mean(rng.choice(g1[h], size=len(g1[h]), replace=True)) for h in t_obs]); by1 -= by1[0]
            r0b, _, _ = fit_ode(by3, by1, coupled=False)
            r1b, _, _ = fit_ode(by3, by1, coupled=True)
            b_alphas.append(np.exp(r1b.x[3]))
            aic0_b = len(t_obs)*np.log(r0b.fun/len(t_obs) + 1e-12) + 6
            aic1_b = len(t_obs)*np.log(r1b.fun/len(t_obs) + 1e-12) + 8
            b_daics.append(aic0_b - aic1_b)

        ode_diag.append({
            "gene": g,
            "rmse_unc": rmse0, "rmse_cpl": rmse1,
            "loocv_r2_unc": loocv_r2_0, "loocv_r2_cpl": loocv_r2_1,
            "loocv_rmse_unc": loocv_rmse0, "loocv_rmse_cpl": loocv_rmse1,
            "dw_unc": dw0, "dw_cpl": dw1,
            "shapiro_p_cpl": p_shap1,
            "alpha_est": np.exp(res1.x[3]),
            "alpha_ci_lo": np.percentile(b_alphas, 2.5), "alpha_ci_hi": np.percentile(b_alphas, 97.5),
            "daic_ci_lo": np.percentile(b_daics, 2.5), "daic_ci_hi": np.percentile(b_daics, 97.5),
            "multistart_rss_std": np.std(rss_starts),
        })
    od_df = pd.DataFrame(ode_diag)
    od_df.to_csv(os.path.join(RES_DIR, "rev_m2_ode_diagnostics.csv"), index=False)
    print(od_df.round(4).to_string(index=False))

# ==============================================================================
# MODULE 3 RE-ANALYSIS: Human Subject vs Sample Counts, Interaction Regression, LOO, Bootstrap, Outliers
# ==============================================================================
def reanalyze_module3():
    print("\n=================================================================")
    print("MODULE 3 RE-ANALYSIS: Human GSE29378 Sex x FOS Interaction, LOO, Bootstrap & Outliers")
    print("=================================================================")
    df = pd.read_csv(os.path.join(RES_DIR, "m3_human_sample_panel.csv"))
    print(f"Total samples: {len(df)}, unique subjects: {df['subjectnumber'].nunique()}")
    subj_meta = df.groupby("subjectnumber").agg(
        sex=("sex", "first"), diagnosis=("diagnosis", "first"),
        age=("age", "first"), pmi=("pmi", "first"),
        regions=("region", lambda s: "+".join(sorted(s)))
    )
    print("Subject breakdown (Regions x Sex x Diagnosis):")
    print(subj_meta.groupby(["regions", "sex", "diagnosis"]).size())

    ca1 = df[df["region"] == "CA1"].copy()
    print(f"\nCA1 samples total={len(ca1)}, unique subjects={ca1['subjectnumber'].nunique()}")
    print("CA1 missing age/pmi:", ca1[["subjectnumber", "sex", "diagnosis", "age", "pmi"]][ca1["age"].isna() | ca1["pmi"].isna()])
    ca1_cc = ca1.dropna(subset=["age", "pmi"]).copy().reset_index(drop=True)
    print(f"CA1 complete covariates: n={len(ca1_cc)} unique subjects (Female={sum(ca1_cc['sex']=='Female')}, Male={sum(ca1_cc['sex']=='Male')})")

    for partner in ["PGR", "ESR1"]:
        print(f"\n--- Human CA1: FOS ~ {partner} * Sex + Diagnosis + Age + PMI (n={len(ca1_cc)} subjects) ---")
        mod_int = smf.ols(f"FOS ~ {partner} * C(sex) + C(diagnosis) + age + pmi", data=ca1_cc).fit()
        print(f"  Interaction {partner}:C(sex)[T.Male]: beta={mod_int.params[f'{partner}:C(sex)[T.Male]']:.4f}, SE={mod_int.bse[f'{partner}:C(sex)[T.Male]']:.4f}, t={mod_int.tvalues[f'{partner}:C(sex)[T.Male]']:.3f}, p={mod_int.pvalues[f'{partner}:C(sex)[T.Male]']:.4f}")
        # Cook's distance & Studentized residuals
        infl = mod_int.get_influence()
        cooks_d = infl.cooks_distance[0]
        stud_res = infl.resid_studentized_external
        print(f"  Max Cook's D = {np.max(cooks_d):.4f} (threshold 4/n = {4/len(ca1_cc):.4f}), max |studentized resid| = {np.max(np.abs(stud_res)):.3f}")
        _, p_res_norm = shapiro(mod_int.resid)
        print(f"  Residual normality Shapiro-Wilk p = {p_res_norm:.4f}")

        # Stratified partial correlations + exact permutation p + Bootstrap 95% CI + Leave-one-out sensitivity
        def partial_corr_stats(sub_df):
            X = sm.add_constant(pd.get_dummies(sub_df[["diagnosis", "age", "pmi"]], drop_first=True).astype(float))
            rf = sm.OLS(sub_df["FOS"].astype(float), X).fit().resid.values
            rp = sm.OLS(sub_df[partner].astype(float), X).fit().resid.values
            r_obs, p_obs = pearsonr(rf, rp)
            return r_obs, p_obs, rf, rp

        f_df = ca1_cc[ca1_cc["sex"] == "Female"].reset_index(drop=True)
        m_df = ca1_cc[ca1_cc["sex"] == "Male"].reset_index(drop=True)
        rf_obs, pf_obs, res_f_fos, res_f_p = partial_corr_stats(f_df)
        rm_obs, pm_obs, res_m_fos, res_m_p = partial_corr_stats(m_df)

        # Bootstrap 95% CI of partial correlations within each sex
        def boot_part_ci(sub_df, n_boot=2000):
            vals = []
            for _ in range(n_boot):
                b = sub_df.sample(n=len(sub_df), replace=True, random_state=int(rng.integers(0, 1e9)))
                try:
                    r_b, _, _, _ = partial_corr_stats(b)
                    vals.append(r_b)
                except Exception:
                    pass
            return np.percentile(vals, [2.5, 97.5])
        ci_f = boot_part_ci(f_df)
        ci_m = boot_part_ci(m_df)

        # Fisher z with df = n - 3 - k (k=3 covariates -> n - 6)
        se_z = np.sqrt(1/(len(f_df)-6) + 1/(len(m_df)-6))
        z_obs = (np.arctanh(rf_obs) - np.arctanh(rm_obs)) / se_z
        p_z_obs = 2 * (1 - norm.cdf(abs(z_obs)))

        # Permutation test shuffling sex labels across the 31 CA1 subjects (n_perm=5000)
        n_perm = 5000
        perm_diffs = []
        for _ in range(n_perm):
            shuf = ca1_cc.copy()
            shuf["sex"] = rng.permutation(shuf["sex"].values)
            r1, _, _, _ = partial_corr_stats(shuf[shuf["sex"] == "Female"])
            r2, _, _, _ = partial_corr_stats(shuf[shuf["sex"] == "Male"])
            perm_diffs.append(np.arctanh(np.clip(r1, -0.999, 0.999)) - np.arctanh(np.clip(r2, -0.999, 0.999)))
        obs_dz = np.arctanh(rf_obs) - np.arctanh(rm_obs)
        p_perm_sex = (np.sum(np.abs(perm_diffs) >= abs(obs_dz)) + 1) / (n_perm + 1)

        # Leave-one-out sensitivity across all 31 subjects
        loo_rf, loo_rm, loo_pz, loo_pint = [], [], [], []
        for idx in range(len(ca1_cc)):
            sub_loo = ca1_cc.drop(index=idx).reset_index(drop=True)
            fl = sub_loo[sub_loo["sex"] == "Female"]
            ml_ = sub_loo[sub_loo["sex"] == "Male"]
            r_fl, _, _, _ = partial_corr_stats(fl)
            r_ml, _, _, _ = partial_corr_stats(ml_)
            se_l = np.sqrt(1/(len(fl)-6) + 1/(len(ml_)-6))
            zl = (np.arctanh(r_fl) - np.arctanh(r_ml)) / se_l
            loo_rf.append(r_fl); loo_rm.append(r_ml)
            loo_pz.append(2 * (1 - norm.cdf(abs(zl))))
            m_l = smf.ols(f"FOS ~ {partner} * C(sex) + C(diagnosis) + age + pmi", data=sub_loo).fit()
            loo_pint.append(m_l.pvalues[f"{partner}:C(sex)[T.Male]"])

        print(f"  Female partial r = {rf_obs:+.4f} (p={pf_obs:.4f}, 95% Boot CI [{ci_f[0]:+.3f}, {ci_f[1]:+.3f}])")
        print(f"  Male   partial r = {rm_obs:+.4f} (p={pm_obs:.4f}, 95% Boot CI [{ci_m[0]:+.3f}, {ci_m[1]:+.3f}])")
        print(f"  Fisher z (df=n-6): z={z_obs:+.3f}, p={p_z_obs:.4f} | Sex-label Permutation (n=5000) p={p_perm_sex:.4f}")
        print(f"  LOO range: r_F=[{min(loo_rf):+.3f}, {max(loo_rf):+.3f}], r_M=[{min(loo_rm):+.3f}, {max(loo_rm):+.3f}], p_z=[{min(loo_pz):.4f}, {max(loo_pz):.4f}], p_interaction=[{min(loo_pint):.4f}, {max(loo_pint):.4f}]")

if __name__ == "__main__":
    reanalyze_module1()
    reanalyze_module2()
    reanalyze_module3()
