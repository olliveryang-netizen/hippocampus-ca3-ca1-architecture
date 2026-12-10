import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"

def run_module2():
    cnt_path = os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz")
    df = pd.read_csv(cnt_path, sep="\t")
    # Identify gene symbol column
    print("Columns[0:3]:", list(df.columns[:3]))
    # Keep numeric sample columns and aggregate by gene.name
    sample_cols = [c for c in df.columns if c.startswith("CA1_") or c.startswith("CA3_") or c.startswith("DG_")]
    df_sub = df[["gene.name"] + sample_cols].dropna(subset=["gene.name"]).copy()
    df_sub = df_sub.groupby("gene.name")[sample_cols].sum()

    # CPM + log2(CPM + 1)
    lib_sizes = df_sub.sum(axis=0)
    cpm = df_sub.div(lib_sizes, axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)

    # Parse metadata
    tp_hours = {
        "HC": 0.0, "0.25h": 0.25, "0.5h": 0.5, "1h": 1.0, "1.5h": 1.5,
        "2h": 2.0, "4h": 4.0, "6h": 6.0, "8h": 8.0, "18h": 18.0, "24h": 24.0
    }
    meta = []
    for c in sample_cols:
        parts = c.split("_")
        reg = parts[0]
        tp = parts[1]
        # Note: check if there's 6h EE vs 6h HC etc.
        meta.append({"sample": c, "region": reg, "tp_label": tp, "hours": tp_hours.get(tp, np.nan)})
    meta_df = pd.DataFrame(meta)
    meta_df.to_csv(os.path.join(RES_DIR, "m2_sample_meta.csv"), index=False)

    # Panel of genes
    panel = [
        "Fos", "Fosb", "Fosl2", "Arc", "Egr1", "Egr2", "Npas4", "Nr4a1", "Homer1", "Jun", "Junb",
        "Ar", "Esr1", "Esr2", "Gper1", "Pgr", "Oxtr",
        "Bdnf", "Ntrk2", "Grin2a", "Grin2b", "Gria1", "Gria2", "Camk2a", "Dlg4", "Grik4", "Wfs1", "Bok"
    ]
    panel_avail = [g for g in panel if g in log_cpm.index]
    print(f"Panel genes available in GSE283483: {len(panel_avail)}/{len(panel)}")

    # Compute mean & SEM per region x timepoint
    records = []
    for g in panel_avail:
        for reg in ["CA3", "CA1", "DG"]:
            sub_m = meta_df[meta_df["region"] == reg]
            hc_vals = log_cpm.loc[g, sub_m[sub_m["tp_label"] == "HC"]["sample"]].values
            hc_mean = np.mean(hc_vals)
            for tp, grp in sub_m.groupby("tp_label"):
                vals = log_cpm.loc[g, grp["sample"]].values
                records.append({
                    "gene": g,
                    "region": reg,
                    "tp_label": tp,
                    "hours": grp["hours"].iloc[0],
                    "n": len(vals),
                    "mean_log2cpm": float(np.mean(vals)),
                    "sem_log2cpm": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                    "log2fc_vs_HC": float(np.mean(vals) - hc_mean),
                })
    tdf = pd.DataFrame(records).sort_values(["gene", "region", "hours"])
    tdf.to_csv(os.path.join(RES_DIR, "m2_timecourse_summary.csv"), index=False)

    # Print Fos & key IEGs / receptors trajectory in CA3 vs CA1
    print("\n=== Fos Dynamics (log2FC vs Home Cage) in CA3 vs CA1 ===")
    fos_piv = tdf[(tdf["gene"] == "Fos") & (tdf["region"].isin(["CA3", "CA1"]))].pivot(index="hours", columns="region", values="log2fc_vs_HC")
    fos_mean = tdf[(tdf["gene"] == "Fos") & (tdf["region"].isin(["CA3", "CA1"]))].pivot(index="hours", columns="region", values="mean_log2cpm")
    print(pd.concat({"log2FC_CA3": fos_piv["CA3"], "log2FC_CA1": fos_piv["CA1"], "mean_CA3": fos_mean["CA3"], "mean_CA1": fos_mean["CA1"]}, axis=1).round(3))

    # Kinetic summary metrics per gene (CA3 vs CA1)
    kin_rows = []
    for g in panel_avail:
        row = {"gene": g}
        for reg in ["CA3", "CA1"]:
            sub = tdf[(tdf["gene"] == g) & (tdf["region"] == reg)].sort_values("hours")
            hrs = sub["hours"].values
            fc = sub["log2fc_vs_HC"].values
            mn = sub["mean_log2cpm"].values
            idx_max = int(np.argmax(fc))
            row[f"{reg}_baseline"] = mn[0]
            row[f"{reg}_peak_log2fc"] = fc[idx_max]
            row[f"{reg}_t_peak_h"] = hrs[idx_max]
            row[f"{reg}_auc_pos"] = float(np.trapezoid(np.maximum(fc, 0), hrs))
        kin_rows.append(row)
    kdf = pd.DataFrame(kin_rows)
    kdf.to_csv(os.path.join(RES_DIR, "m2_kinetics_summary.csv"), index=False)
    print("\n=== Kinetic Summary (IEGs + Hormone Receptors + Plasticity) ===")
    print(kdf[["gene", "CA3_baseline", "CA1_baseline", "CA3_peak_log2fc", "CA1_peak_log2fc", "CA3_t_peak_h", "CA1_t_peak_h", "CA3_auc_pos", "CA1_auc_pos"]].round(3).to_string(index=False))

    # Coupled ODE Dynamical Model: CA3 -> CA1 Fos & IEG Transfer
    # Model 1 (Uncoupled local drive + decay): d(y1)/dt = b0 + b1*u(t) - k1*y1(t)
    # Model 2 (CA3->CA1 coupled feedforward + decay): d(y1)/dt = b0 + b1*u(t) + alpha*y3(t) - k1*y1(t)
    # Using observed mean Delta log2CPM (y3(t), y1(t)) interpolated across [0, 24h] with novel-env pulse u(t) = exp(-t / tau_u)
    ode_rows = []
    for g in ["Fos", "Fosb", "Arc", "Egr1", "Npas4", "Nr4a1", "Homer1", "Bdnf"]:
        sub3 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA3")].sort_values("hours")
        sub1 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA1")].sort_values("hours")
        t_obs = sub3["hours"].values
        y3 = sub3["log2fc_vs_HC"].values
        y1 = sub1["log2fc_vs_HC"].values

        # Numerical integration on fine grid (dt = 0.05 h)
        t_fine = np.arange(0.0, 24.0 + 1e-9, 0.05)
        y3_fine = np.interp(t_fine, t_obs, y3)
        obs_idx = [int(round(t / 0.05)) for t in t_obs]

        def sim_model(params, coupled=False):
            b1, k1, tau_u = np.exp(params[0]), np.exp(params[1]), np.exp(params[2])
            alpha = params[3] if coupled else 0.0
            y = np.zeros_like(t_fine)
            for i in range(1, len(t_fine)):
                u = np.exp(-t_fine[i-1] / tau_u)
                dy = b1 * u + alpha * y3_fine[i-1] - k1 * y[i-1]
                y[i] = y[i-1] + 0.05 * dy
            return y[obs_idx]

        def loss_fn(params, coupled=False):
            pred = sim_model(params, coupled=coupled)
            return float(np.sum((pred - y1) ** 2))

        res0 = minimize(loss_fn, x0=[0.5, -0.3, -0.7], args=(False,), method="Nelder-Mead", options={"maxiter": 4000})
        res1 = minimize(loss_fn, x0=[res0.x[0], res0.x[1], res0.x[2], 0.3], args=(True,), method="Nelder-Mead", options={"maxiter": 6000})

        n = len(t_obs)
        rss0, rss1 = res0.fun, res1.fun
        aic0 = n * np.log(rss0 / n + 1e-12) + 2 * 3
        aic1 = n * np.log(rss1 / n + 1e-12) + 2 * 4
        ss_tot = np.sum((y1 - np.mean(y1)) ** 2)
        r2_0 = 1.0 - rss0 / ss_tot
        r2_1 = 1.0 - rss1 / ss_tot
        # Also correlate dynamic CA3(t) vs CA1(t)
        r_dyn, p_dyn = pearsonr(y3, y1)
        ode_rows.append({
            "gene": g,
            "r_ca3_ca1_time": r_dyn,
            "uncoupled_R2": r2_0,
            "coupled_R2": r2_1,
            "uncoupled_AIC": aic0,
            "coupled_AIC": aic1,
            "delta_AIC": aic0 - aic1,
            "alpha_ca3_to_ca1": float(res1.x[3]),
            "k_decay_ca1": float(np.exp(res1.x[1])),
        })
    ode_df = pd.DataFrame(ode_rows)
    ode_df.to_csv(os.path.join(RES_DIR, "m2_ode_coupling.csv"), index=False)
    print("\n=== Coupled ODE Model: CA3 -> CA1 Drive vs Uncoupled Local Model ===")
    print(ode_df.round(4).to_string(index=False))

    # Dynamic co-expression of Fos with hormone receptors & plasticity genes in CA3 vs CA1 across 45/46 samples
    ca3_samples = meta_df[meta_df["region"] == "CA3"]["sample"].tolist()
    ca1_samples = meta_df[meta_df["region"] == "CA1"]["sample"].tolist()
    coexp_rows = []
    for g in panel_avail:
        if g == "Fos":
            continue
        r3, p3 = pearsonr(log_cpm.loc["Fos", ca3_samples], log_cpm.loc[g, ca3_samples])
        r1, p1 = pearsonr(log_cpm.loc["Fos", ca1_samples], log_cpm.loc[g, ca1_samples])
        # Fisher z comparison between CA1 and CA3
        z3 = np.arctanh(np.clip(r3, -0.999, 0.999))
        z1 = np.arctanh(np.clip(r1, -0.999, 0.999))
        se = np.sqrt(1/(len(ca3_samples)-3) + 1/(len(ca1_samples)-3))
        z_diff = (z1 - z3) / se
        from scipy.stats import norm
        p_diff = 2 * (1 - norm.cdf(abs(z_diff)))
        coexp_rows.append({
            "partner": g, "r_Fos_CA3": r3, "p_CA3": p3, "r_Fos_CA1": r1, "p_CA1": p1, "z_CA1_minus_CA3": z_diff, "p_diff": p_diff
        })
    cdf = pd.DataFrame(coexp_rows).sort_values("r_Fos_CA1", ascending=False)
    cdf.to_csv(os.path.join(RES_DIR, "m2_fos_dynamic_coexpression.csv"), index=False)
    print("\n=== Dynamic Fos Co-expression across NE time-course (CA3 vs CA1) ===")
    print(cdf.round(4).to_string(index=False))

if __name__ == "__main__":
    run_module2()
