import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import pearsonr
from scipy.signal import lfilter

RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"
FIG_DIR = os.path.join(RES_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def make_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.5), dpi=300)

    # Panel A: Primary CA3 -> CA1 projection density by sex (n=29)
    ax = axes[0, 0]
    conn = pd.read_csv(os.path.join(RES_DIR, "m1_connectivity_all.csv"))
    prim = conn[conn["is_primary_ca3"]].copy()
    sns.boxplot(data=prim, x="sex", y="ca1_ipsi_density", hue="sex", order=["F", "M"],
                palette={"F": "#D95F02", "M": "#1B9E77"}, width=0.45, showcaps=True,
                boxprops={"alpha": 0.35}, fliersize=0, legend=False, ax=ax)
    sns.stripplot(data=prim, x="sex", y="ca1_ipsi_density", order=["F", "M"],
                  hue="is_grik4", palette={False: "#4D4D4D", True: "#E7298A"},
                  size=6, jitter=0.14, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Female (n=7)", "Male (n=22)"])
    ax.set_ylim(-0.02, 0.55)
    ax.set_xlabel("")
    ax.set_ylabel("Ipsilateral CA1 Projection Density")
    ax.set_title("A. Allen CA3→CA1 Projection Density by Sex (n=29)")
    ax.text(0.36, 0.96,
            "No detectable sex difference\nMW p = 0.28 | Cliff's δ = +0.29\nNorm. Vol. p = 0.60\nPower (d=0.5) = 0.20",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Other / WT", "Grik4-Cre (CA3)"], title="Line", loc="upper right", frameon=True)

    # Panel B: Allen ISH log2(CA1sp / CA3sp) spatial expression polarization
    ax = axes[0, 1]
    ish = pd.read_csv(os.path.join(RES_DIR, "allen_ish_ca1_ca3_ratios.csv")).dropna(subset=["log2_CA1sp_vs_CA3sp"])
    focus_genes = ["Wfs1", "Vip", "Ar", "Homer1", "Nr4a1", "Fos", "Fosb", "Egr1", "Cyp19a1", "Arc", "Npas4",
                   "Esr1", "Oxtr", "Pgr", "Esr2", "Bdnf", "Cacna1c", "Grik4", "Bok"]
    sub = ish[ish["gene"].isin(focus_genes)].sort_values("log2_CA1sp_vs_CA3sp")
    colors = ["#2B5C8F" if v < 0 else "#C0392B" for v in sub["log2_CA1sp_vs_CA3sp"]]
    ax.barh(sub["gene"], sub["log2_CA1sp_vs_CA3sp"], color=colors, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_xlabel("log2(CA1sp / CA3sp Expression Energy)")
    ax.set_title("B. Allen ISH Subfield Expression Polarization")
    ax.text(0.03, 0.94, "← CA3sp-enriched\n(Esr1/2, Pgr, Oxtr, Bdnf)", transform=ax.transAxes, fontsize=7.8, color="#2B5C8F", va="top")
    ax.text(0.97, 0.07, "CA1sp-enriched →\n(Fos, IEGs, Ar, Wfs1)", transform=ax.transAxes, fontsize=7.8, color="#C0392B", ha="right")

    # Panel C: Dorsoventral Transcriptional Gradients in CA1 (Moran's I annotated)
    ax = axes[1, 0]
    vdf = pd.read_csv(os.path.join(RES_DIR, "m1_ca1_ipsi_voxels.csv"))
    bins = np.linspace(vdf["dv"].min(), vdf["dv"].max(), 9)
    vdf["dv_bin"] = pd.cut(vdf["dv"], bins=bins, labels=False)
    for g, col, lbl in [("Fos", "#C0392B", "Fos (r_DV=-0.59, I=0.79)"),
                        ("Wfs1", "#E67E22", "Wfs1 (r_DV=-0.73, I=0.81)"),
                        ("Ar", "#1B9E77", "Ar (r_DV=+0.43, I=0.79)"),
                        ("Esr1", "#7570B3", "Esr1 (r_DV=+0.70, I=0.60)")]:
        z = (vdf[g] - vdf[g].mean()) / vdf[g].std()
        tmp = pd.DataFrame({"dv_bin": vdf["dv_bin"], "z": z}).dropna()
        grp = tmp.groupby("dv_bin")["z"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(grp["dv_bin"], grp["mean"], yerr=grp["sem"], marker="o", lw=1.8, capsize=3, color=col, label=lbl)
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.set_xlabel("CA1 Dorsoventral Bin (0=Dorsal → 7=Ventral; n=681 voxels)")
    ax.set_ylabel("Standardized ISH Expression (z-score)")
    ax.set_title("C. Dorsoventral Transcriptional Gradients (Moran's I ≥ 0.60)")
    ax.legend(loc="upper left", frameon=True)

    # Panel D: Unadjusted vs Coordinate-Adjusted Spatial Block Bootstrap (600um blocks)
    ax = axes[1, 1]
    sp = pd.read_csv(os.path.join(RES_DIR, "rev_m1_spatial_block_rigor.csv"))
    pairs = [
        ("All_CA1", "Fos"),
        ("All_CA1", "Wfs1"),
        ("Dorsal_CA1", "Fos"),
        ("Dorsal_CA1", "Egr1"),
        ("Dorsal_CA1", "Wfs1"),
        ("Ventral_CA1", "Fos"),
        ("Ventral_CA1", "Ar"),
    ]
    rho_v, rho_lo, rho_hi, part_v, part_lo, part_hi, p_part = [], [], [], [], [], [], []
    for st, gn in pairs:
        row = sp[(sp["stratum"] == st) & (sp["gene"] == gn)].iloc[0]
        rho_v.append(row["rho_voxel"]); rho_lo.append(row["rho_voxel"] - row["ci_rho_lo"]); rho_hi.append(row["ci_rho_hi"] - row["rho_voxel"])
        part_v.append(row["r_part_voxel"]); part_lo.append(row["r_part_voxel"] - row["ci_part_lo"]); part_hi.append(row["ci_part_hi"] - row["r_part_voxel"])
        p_part.append(row["p_perm_part_block"])
    y = np.arange(len(pairs))
    h = 0.36
    ax.barh(y + h/2, rho_v, xerr=[rho_lo, rho_hi], height=h, color="#999999", alpha=0.8, capsize=2.5, label="Unadjusted ρ (95% block CI)")
    ax.barh(y - h/2, part_v, xerr=[part_lo, part_hi], height=h, color="#2B5C8F", alpha=0.9, capsize=2.5, label="AP/DV/ML-adjusted r (95% block CI)")
    for i, (pv, pp) in enumerate(zip(part_v, p_part)):
        if pp < 0.05:
            ax.text(max(pv, 0) + part_hi[i] + 0.03, i - h/2, f"p_blk={pp:.3f}*", va="center", fontsize=7.5, color="#2B5C8F", fontweight="bold")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["All CA1: Fos", "All CA1: Wfs1", "Dorsal: Fos", "Dorsal: Egr1", "Dorsal: Wfs1", "Ventral: Fos", "Ventral: Ar"])
    ax.set_xlim(-0.35, 0.98)
    ax.set_xlabel("Spatial Correlation (600 µm Block Bootstrap 95% CI)")
    ax.set_title("D. Spatial Autocorrelation & Coordinate Adjustment")
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig1_Allen_CA3_CA1_Spatial_Architecture.png"), dpi=300)
    plt.close()

def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), dpi=300)
    tdf = pd.read_csv(os.path.join(RES_DIR, "m2_timecourse_summary.csv"))
    ode = pd.read_csv(os.path.join(RES_DIR, "rev_m2_ode_stable_diagnostics.csv"))
    coexp = pd.read_csv(os.path.join(RES_DIR, "m2_fos_dynamic_coexpression.csv"))

    # Panel A: Fos and Arc timecourse CA3 vs CA1 with Region x Time p-values
    ax = axes[0, 0]
    for gene, ls, mk in [("Fos", "-", "o"), ("Arc", "--", "s")]:
        for reg, col in [("CA3", "#2B5C8F"), ("CA1", "#C0392B")]:
            sub = tdf[(tdf["gene"] == gene) & (tdf["region"] == reg)].sort_values("hours")
            ax.errorbar(sub["hours"], sub["log2fc_vs_HC"], yerr=sub["sem_log2cpm"],
                        ls=ls, marker=mk, ms=4.5, lw=1.7, capsize=2.5, color=col,
                        label=f"{gene} ({reg})")
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.set_xlim(-0.3, 8.5)
    ax.set_xlabel("Time After Novel Environment Exposure (h)")
    ax.set_ylabel("log2 Fold-Change vs. Home Cage")
    ax.set_title("A. Fos & Arc Trajectories Across 11 Time Points (0–8 h)")
    ax.text(0.97, 0.54,
            "Region × Time ANOVA:\nFos: F=1.29, p=0.255\nArc: F=1.43, p=0.187\nFosb: F=2.03, p=0.043\nEgr2: F=3.65, FDR=0.016",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    ax.legend(ncol=2, loc="upper right", frameon=True)

    # Panel B: Exploratory Coupled ODE curves for Arc & Homer1
    ax = axes[0, 1]
    t_fine = np.arange(0.0, 8.0 + 1e-9, 0.01)
    for g, col in [("Arc", "#C0392B"), ("Homer1", "#1B9E77")]:
        sub3 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA3")].sort_values("hours")
        sub1 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA1")].sort_values("hours")
        t_obs, y3, y1 = sub3["hours"].values, sub3["log2fc_vs_HC"].values, sub1["log2fc_vs_HC"].values
        y3_fine = np.interp(t_fine, t_obs, y3)
        row_o = ode[ode["gene"] == g].iloc[0]
        decay = np.exp(-row_o["k1"] * 0.01)
        drive = row_o["b1"] * np.exp(-t_fine[:-1] / row_o["tau_u"]) + row_o["alpha"] * y3_fine[:-1]
        inp = (drive / row_o["k1"]) * (1.0 - decay)
        y_sim = np.concatenate([[0.0], lfilter([1.0], [1.0, -decay], inp)])
        mask8 = t_obs <= 8.0
        ax.scatter(t_obs[mask8], y1[mask8], color=col, s=38, zorder=4, label=f"{g} Obs CA1")
        ax.plot(t_fine, y_sim, color=col, lw=2.0,
                label=f"{g} Coupled (LOOCV R²={row_o['loocv_R2_cpl']:.2f}, ΔAIC={row_o['delta_AIC']:.1f})")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("CA1 log2FC vs. Home Cage")
    ax.set_title("B. Exploratory Coupled ODE Fits (CA3-Associated Input)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel C: LOOCV R2 Uncoupled vs Coupled across 8 genes
    ax = axes[1, 0]
    ode_s = ode.sort_values("loocv_R2_cpl", ascending=True)
    y = np.arange(len(ode_s))
    h = 0.36
    ax.barh(y - h/2, ode_s["loocv_R2_unc"], height=h, color="#999999", alpha=0.85, label="Uncoupled Local ODE")
    ax.barh(y + h/2, ode_s["loocv_R2_cpl"], height=h, color="#2B5C8F", alpha=0.90, label="CA3-Coupled Exploratory ODE")
    for i, (_, r) in enumerate(ode_s.iterrows()):
        if r["delta_AIC"] > 1.0:
            ax.text(r["loocv_R2_cpl"] + 0.01, i + h/2, f"ΔAIC=+{r['delta_AIC']:.1f}", va="center", fontsize=7.4, color="#2B5C8F")
    ax.set_yticks(y)
    ax.set_yticklabels(ode_s["gene"])
    ax.set_xlim(0.5, 1.15)
    ax.set_xlabel("Leave-One-Timepoint-Out Cross-Validated R²")
    ax.set_title("C. Out-of-Sample LOOCV Performance (11 Timepoints)")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Dynamic Fos Co-expression CA1 vs CA3
    ax = axes[1, 1]
    sel = ["Junb", "Egr2", "Arc", "Nr4a1", "Egr1", "Fosb", "Npas4", "Homer1", "Bdnf", "Gria2", "Esr1", "Gper1"]
    csub = coexp[coexp["partner"].isin(sel)].set_index("partner").loc[sel].reset_index()
    x = np.arange(len(sel))
    w = 0.37
    ax.bar(x - w/2, csub["r_Fos_CA3"], width=w, color="#2B5C8F", alpha=0.85, label="CA3 (n=46 samples)")
    ax.bar(x + w/2, csub["r_Fos_CA1"], width=w, color="#C0392B", alpha=0.85, label="CA1 (n=45 samples)")
    for i, r in csub.iterrows():
        if r["p_diff"] < 0.05:
            y_pos = max(r["r_Fos_CA3"], r["r_Fos_CA1"]) + 0.04
            ax.text(i, y_pos, "*", ha="center", va="bottom", fontsize=12, fontweight="bold", color="#C0392B")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sel, rotation=30, ha="right")
    ax.set_ylabel("Time-Course Correlation with Fos (r)")
    ax.set_title("D. Dynamic Fos Co-expression (Bdnf × Region p=0.0077)")
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig2_Dynamic_CA3_CA1_ODE_Cascade.png"), dpi=300)
    plt.close()

def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.5), dpi=300)
    reg_df = pd.read_csv(os.path.join(RES_DIR, "m3_human_region_sex_effects.csv"))
    pair_df = pd.read_csv(os.path.join(RES_DIR, "m3_paired_ca3_ca1_coupling.csv"))
    hum = pd.read_csv(os.path.join(RES_DIR, "m3_human_sample_panel.csv"))

    # Panel A: Human CA3 vs CA1 Regional Effect
    ax = axes[0, 0]
    sig_r = reg_df[reg_df["reg_CA3_main_p"] < 0.05].sort_values("reg_CA3_main_beta")
    cols = ["#2B5C8F" if b > 0 else "#C0392B" for b in sig_r["reg_CA3_main_beta"]]
    ax.barh(sig_r["gene"], sig_r["reg_CA3_main_beta"], color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_xlabel("Cluster-Robust β (CA3 vs. CA1; 63 samples / 33 subjects)")
    ax.set_title("A. Human Subfield Expression Polarization (p < 0.05)")
    ax.text(0.03, 0.94, "← Higher in CA1\n(FOS, GPER1, OXTR, NTRK2)", transform=ax.transAxes, fontsize=7.8, color="#C0392B", va="top")
    ax.text(0.97, 0.06, "Higher in CA3 →\n(BDNF, GRIK4, SYN1)", transform=ax.transAxes, fontsize=7.8, color="#2B5C8F", ha="right")

    # Panel B: Human Sex Main Effects & PVALB Interaction
    ax = axes[0, 1]
    sex_genes = ["AR", "ESR1", "WFS1", "CREB1", "EGR2", "SST"]
    s_sub = reg_df[reg_df["gene"].isin(sex_genes)].set_index("gene").loc[sex_genes].reset_index()
    pvalb_row = reg_df[reg_df["gene"] == "PVALB"].iloc[0]
    plot_rows = []
    for _, row in s_sub.iterrows():
        plot_rows.append({
            "label": row["gene"],
            "beta": row["sex_Male_main_beta"],
            "ptxt": f"p={row['sex_Male_main_p']:.3f}",
            "col": "#1B9E77" if row["sex_Male_main_beta"] > 0 else "#D95F02",
        })
    plot_rows.append({
        "label": "PVALB (Reg×Sex)",
        "beta": pvalb_row["reg_x_sex_beta"],
        "ptxt": f"p={pvalb_row['reg_x_sex_p']:.3f}",
        "col": "#7570B3",
    })
    p_df = pd.DataFrame(plot_rows)
    ax.barh(p_df["label"], p_df["beta"], color=p_df["col"], alpha=0.88)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    for i, row in p_df.iterrows():
        xp = row["beta"] + (0.03 if row["beta"] >= 0 else -0.03)
        ha = "left" if row["beta"] >= 0 else "right"
        ax.text(xp, i, row["ptxt"], va="center", ha=ha, fontsize=7.8)
    ax.set_xlim(-0.65, 1.25)
    ax.set_xlabel("β (Green=Male>, Orange=Female>, Purple=CA3×Male)")
    ax.set_title("B. Human Sex Differences & PVALB Interaction (n=33 subjects)")

    # Panel C: Paired Subject-Level CA3 vs CA1 Coupling (n=30 paired subjects)
    ax = axes[1, 0]
    p_s = pair_df.sort_values("r_all")
    cols_p = ["#1B9E77" if p < 0.05 else "#AAAAAA" for p in p_s["p_all"]]
    ax.barh(p_s["gene"], p_s["r_all"], color=cols_p, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    for idx, (_, row) in enumerate(p_s.iterrows()):
        if row["p_all"] < 0.05:
            ax.text(row["r_all"] + 0.02, idx, f"r={row['r_all']:.2f}", va="center", fontsize=7.8)
    ax.set_xlim(-0.35, 0.88)
    ax.set_xlabel("Intrasection Paired CA3–CA1 Correlation (n=30 subjects)")
    ax.set_title("C. Within-Subject CA3–CA1 Coupling vs. ESR1/2 Decoupling")

    # Panel D: Human CA1 FOS-PGR Sex-Dependent Co-expression with subject annotations & LOO range
    ax = axes[1, 1]
    ca1 = hum[hum["region"] == "CA1"].dropna(subset=["age", "pmi"]).copy()
    for sx, col, mk in [("Female", "#D95F02", "o"), ("Male", "#1B9E77", "^")]:
        sub = ca1[ca1["sex"] == sx].copy().reset_index(drop=True)
        X = sm.add_constant(pd.get_dummies(sub[["diagnosis", "age", "pmi"]], drop_first=True).astype(float))
        rfos = sm.OLS(sub["FOS"].astype(float), X).fit().resid.values
        rpgr = sm.OLS(sub["PGR"].astype(float), X).fit().resid.values
        r_val, p_val = pearsonr(rpgr, rfos)
        ax.scatter(rpgr, rfos, color=col, marker=mk, s=46, alpha=0.85,
                   label=f"{sx} (n={len(sub)} subj, r={r_val:+.2f}, p={p_val:.4f})")
        m, b = np.polyfit(rpgr, rfos, 1)
        xs = np.linspace(rpgr.min(), rpgr.max(), 50)
        ax.plot(xs, m*xs + b, color=col, lw=1.8)
        for xi, yi, sid, dg in zip(rpgr, rfos, sub["subjectnumber"], sub["diagnosis"]):
            lbl = f"{int(sid)}({dg[0]})"
            ax.annotate(lbl, (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=5.8, alpha=0.75, color=col)
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_ylim(-1.95, 1.65)
    ax.set_xlabel("CA1 PGR Expression (Diag/Age/PMI residual)")
    ax.set_ylabel("CA1 FOS Expression (Diag/Age/PMI residual)")
    ax.set_title("D. Sex-Dependent CA1 FOS–PGR Co-expression (n=31 subjects)")
    ax.text(0.03, 0.04,
            "Fisher z p_diff=0.0072 | Perm p=0.0138\nPGR×Sex OLS p=0.0574\nLOO r_F=[+0.58,+0.88], r_M=[-0.43,-0.15]",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig3_Human_Paired_CA3_CA1_Sex_Differences.png"), dpi=300)
    plt.close()

def make_fig4():
    ish = pd.read_csv(os.path.join(RES_DIR, "allen_ish_ca1_ca3_ratios.csv"))
    kin = pd.read_csv(os.path.join(RES_DIR, "m2_kinetics_summary.csv"))
    reg = pd.read_csv(os.path.join(RES_DIR, "m3_human_region_sex_effects.csv"))

    pairs = [
        ("Fos", "FOS"), ("Fosb", "FOSB"), ("Arc", "ARC"), ("Egr1", "EGR1"),
        ("Homer1", "HOMER1"), ("Nr4a1", "NR4A1"), ("Npas4", "NPAS4"),
        ("Ar", "AR"), ("Esr1", "ESR1"), ("Esr2", "ESR2"), ("Pgr", "PGR"), ("Oxtr", "OXTR"),
        ("Bdnf", "BDNF"), ("Grik4", "GRIK4"), ("Wfs1", "WFS1"), ("Bok", "BOK")
    ]
    rows = []
    for mg, hg in pairs:
        ish_v = ish.loc[ish["gene"] == mg, "log2_CA1sp_vs_CA3sp"].values
        m_ish = float(ish_v[0]) if len(ish_v) else np.nan
        k_row = kin[kin["gene"] == mg]
        if len(k_row):
            a1 = k_row["CA1_auc_pos"].values[0] + 0.1
            a3 = k_row["CA3_auc_pos"].values[0] + 0.1
            m_dyn = float(np.log2(a1 / a3))
        else:
            m_dyn = np.nan
        r_row = reg[reg["gene"] == hg]
        h_reg = float(-r_row["reg_CA3_main_beta"].values[0]) if len(r_row) else np.nan
        h_sex = float(-r_row["sex_Male_main_beta"].values[0]) if len(r_row) else np.nan
        rows.append({
            "Gene (Mouse / Human)": f"{mg} / {hg}",
            "Mouse Allen ISH\n(CA1 vs CA3)": m_ish,
            "Mouse NE Dynamics\n(CA1 vs CA3 pos-AUC)": m_dyn,
            "Human Cohort\n(CA1 vs CA3)": h_reg,
            "Human Sex Bias\n(Female vs Male)": h_sex,
        })
    hdf = pd.DataFrame(rows).set_index("Gene (Mouse / Human)")
    hdf_z = hdf.apply(lambda c: c / (np.nanstd(c) + 1e-9))
    annot_txt = hdf.apply(lambda col: col.map(lambda v: "N.D." if pd.isna(v) else f"{0.0 if abs(v) < 0.005 else v:.2f}"))

    fig, ax = plt.subplots(figsize=(8.4, 6.8), dpi=300)
    sns.heatmap(hdf_z, annot=annot_txt, fmt="", cmap="RdBu_r", center=0,
                linewidths=0.6, linecolor="white", cbar_kws={"label": "Column-Normalized Effect"}, ax=ax)
    ax.set_title("Cross-Scale Regional & Sex-Bias Synthesis Along the CA3–CA1 Axis\n(Positive = CA1-enriched or Female-biased; Negative = CA3-enriched or Male-biased)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig4_CrossSpecies_Multimodal_Synthesis.png"), dpi=300)
    plt.close()

def make_tables():
    t1 = pd.DataFrame([
        {"Dataset": "Allen Mouse Brain Connectivity Atlas", "Species": "Mus musculus", "Modality": "AAV anterograde tracing (CCFv3)", "Independent Units": "84 unique donors (56M/28F); 29 primary CA3 donors (22M/7F)", "Analysis Role": "Macro-scale CA3→CA1 projection density & normalized volume comparison"},
        {"Dataset": "Allen Mouse Brain ISH Atlas", "Species": "Mus musculus", "Modality": "In situ hybridization (200 µm CCFv3)", "Independent Units": "40 curated genes (105 datasets; 681 CA1 / 418 CA3 voxels in 66 blocks)", "Analysis Role": "Dorsoventral transcriptional gradients & spatial block-adjusted coupling"},
        {"Dataset": "NCBI GEO GSE283483", "Species": "Mus musculus", "Modality": "Bulk RNA-seq (0–24 h NE recovery)", "Independent Units": "136 tissue samples (CA1=45, CA3=46, DG=45) across 11 time points", "Analysis Role": "Region × Time ANOVA, bootstrap AUC, & exploratory CA3–CA1 ODE modeling"},
        {"Dataset": "NCBI GEO GSE29378", "Species": "Homo sapiens", "Modality": "Illumina HumanHT-12 v3 (GPL6947)", "Independent Units": "63 tissue samples from 33 unique subjects (30 paired CA1+CA3; 31 CA1 with full cov.)", "Analysis Role": "Cluster-robust subfield/sex regression & CA1 FOS–PGR/ESR1 co-expression"},
    ])
    t1.to_csv(os.path.join(RES_DIR, "Table1_Study_Cohorts.csv"), index=False)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_tables()
    print("Regenerated all 4 revised figures and Table 1 cleanly.")
