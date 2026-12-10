import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import spearmanr, pearsonr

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
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=300)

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
    ax.set_xlabel("")
    ax.set_ylabel("Ipsilateral CA1 Projection Density")
    ax.set_title("A. Allen CA3→CA1 Structural Density by Sex (n=29)")
    ax.text(0.5, 0.92, "Mann-Whitney p = 0.28\nOLS (adj. inj.): p = 0.88", transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, ["Other / WT", "Grik4-Cre (CA3)"], title="Line", loc="upper right", frameon=True)

    # Panel B: Allen ISH log2(CA1sp / CA3sp) asymmetry
    ax = axes[0, 1]
    ish = pd.read_csv(os.path.join(RES_DIR, "allen_ish_ca1_ca3_ratios.csv")).dropna(subset=["log2_CA1sp_vs_CA3sp"])
    focus_genes = ["Wfs1", "Vip", "Ar", "Homer1", "Nr4a1", "Fos", "Fosb", "Egr1", "Cyp19a1", "Arc", "Npas4",
                   "Esr1", "Oxtr", "Pgr", "Esr2", "Bdnf", "Cacna1c", "Grik4", "Bok"]
    sub = ish[ish["gene"].isin(focus_genes)].sort_values("log2_CA1sp_vs_CA3sp")
    colors = ["#2B5C8F" if v < 0 else "#C0392B" for v in sub["log2_CA1sp_vs_CA3sp"]]
    ax.barh(sub["gene"], sub["log2_CA1sp_vs_CA3sp"], color=colors, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_xlabel("log2(CA1sp / CA3sp Expression Energy)")
    ax.set_title("B. Allen ISH Subfield Polarization (CA3 vs. CA1)")
    ax.text(0.03, 0.93, "← CA3sp-enriched\n(Esr1/2, Pgr, Oxtr, Bdnf)", transform=ax.transAxes, fontsize=7.8, color="#2B5C8F", va="top")
    ax.text(0.97, 0.08, "CA1sp-enriched →\n(Fos, IEGs, Ar, Wfs1)", transform=ax.transAxes, fontsize=7.8, color="#C0392B", ha="right")

    # Panel C: Dorsoventral (DV) Axis Opposing Gradients in Mouse CA1 (n=681 voxels)
    ax = axes[1, 0]
    vdf = pd.read_csv(os.path.join(RES_DIR, "m1_ca1_ipsi_voxels.csv"))
    # Bin by DV coordinate
    bins = np.linspace(vdf["dv"].min(), vdf["dv"].max(), 9)
    vdf["dv_bin"] = pd.cut(vdf["dv"], bins=bins, labels=False)
    for g, col, lbl in [("Fos", "#C0392B", "Fos (r_DV = -0.59)"),
                        ("Wfs1", "#E67E22", "Wfs1 (r_DV = -0.73)"),
                        ("Ar", "#1B9E77", "Ar (r_DV = +0.43)"),
                        ("Esr1", "#7570B3", "Esr1 (r_DV = +0.70)")]:
        # z-score within CA1 voxels for comparable visualization
        z = (vdf[g] - vdf[g].mean()) / vdf[g].std()
        tmp = pd.DataFrame({"dv_bin": vdf["dv_bin"], "z": z}).dropna()
        grp = tmp.groupby("dv_bin")["z"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(grp["dv_bin"], grp["mean"], yerr=grp["sem"], marker="o", lw=1.8, capsize=3, color=col, label=lbl)
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.set_xlabel("CA1 Dorsoventral Coordinate Bin (0=Dorsal → 7=Ventral)")
    ax.set_ylabel("Standardized ISH Expression (z-score)")
    ax.set_title("C. Orthogonal Dorsal–Ventral Molecular Axes in CA1")
    ax.legend(loc="best", frameon=True)

    # Panel D: Stratified Coupling within Dorsal and Ventral CA1
    ax = axes[1, 1]
    strata = pd.read_csv(os.path.join(RES_DIR, "m1_ca1_dv_strata.csv"))
    g_order = ["Wfs1", "Fos", "Homer1", "Egr1", "Bdnf", "Esr2", "Ar", "Esr1"]
    s_sub = strata[strata["gene"].isin(g_order)].copy()
    x = np.arange(len(g_order))
    w = 0.36
    d_vals = [s_sub[(s_sub["stratum"]=="Dorsal_CA1") & (s_sub["gene"]==g)]["r_F_Grik4"].values[0] for g in g_order]
    v_vals = [s_sub[(s_sub["stratum"]=="Ventral_CA1") & (s_sub["gene"]==g)]["r_F_Grik4"].values[0] for g in g_order]
    ax.bar(x - w/2, d_vals, width=w, color="#E66101", alpha=0.88, label="Dorsal CA1 (n=352 voxels)")
    ax.bar(x + w/2, v_vals, width=w, color="#5E3C99", alpha=0.88, label="Ventral CA1 (n=329 voxels)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(g_order, rotation=25)
    ax.set_ylabel("Spearman ρ (CA3 Grik4-Cre Proj. vs. Gene)")
    ax.set_title("D. Stratified 3D Structural–Transcriptomic Coupling")
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig1_Allen_CA3_CA1_Spatial_Architecture.png"), dpi=300)
    plt.close()

def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=300)
    tdf = pd.read_csv(os.path.join(RES_DIR, "m2_timecourse_summary.csv"))
    ode = pd.read_csv(os.path.join(RES_DIR, "m2_ode_coupling_nonneg.csv"))
    coexp = pd.read_csv(os.path.join(RES_DIR, "m2_fos_dynamic_coexpression.csv"))

    # Panel A: Fos and Arc timecourse CA3 vs CA1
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
    ax.set_title("A. CA1 Signal Amplification of Fos & Arc Waves (0–8 h)")
    ax.legend(ncol=2, frameon=True)

    # Panel B: Coupled ODE vs Uncoupled fit for Homer1 & Arc
    ax = axes[0, 1]
    from scipy.optimize import minimize
    for g, col, off in [("Arc", "#C0392B", 0.0), ("Homer1", "#1B9E77", 0.0)]:
        sub3 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA3")].sort_values("hours")
        sub1 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA1")].sort_values("hours")
        t_obs, y3, y1 = sub3["hours"].values, sub3["log2fc_vs_HC"].values, sub1["log2fc_vs_HC"].values
        t_fine = np.arange(0.0, 8.0 + 1e-9, 0.05)
        y3_fine = np.interp(t_fine, t_obs, y3)
        row_o = ode[ode["gene"] == g].iloc[0]
        # Re-simulate best coupled curve
        y_sim = np.zeros_like(t_fine)
        for i in range(1, len(t_fine)):
            u = np.exp(-t_fine[i-1] / row_o["tau_u_coupled"])
            dy = row_o["b1_coupled"] * u + row_o["alpha_pos"] * y3_fine[i-1] - row_o["k1_coupled"] * y_sim[i-1]
            y_sim[i] = y_sim[i-1] + 0.05 * dy
        mask8 = t_obs <= 8.0
        ax.scatter(t_obs[mask8], y1[mask8], color=col, s=36, zorder=4, label=f"{g} Obs CA1")
        ax.plot(t_fine, y_sim, color=col, lw=2.0, label=f"{g} Coupled ODE (R²={row_o['coupled_R2']:.3f})")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("CA1 log2FC vs. Home Cage")
    ax.set_title("B. Coupled CA3→CA1 ODE Dynamical Fits (Arc & Homer1)")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Delta AIC & R2 Gain from CA3->CA1 Coupling
    ax = axes[1, 0]
    ode_s = ode.sort_values("delta_AIC", ascending=True)
    cols = ["#2B5C8F" if d > 0 else "#999999" for d in ode_s["delta_AIC"]]
    ax.barh(ode_s["gene"], ode_s["delta_AIC"], color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9)
    ax.axvline(2, color="#C0392B", lw=0.9, ls="--", label="ΔAIC = 2 threshold")
    ax.set_xlabel("ΔAIC (Uncoupled − CA3-Coupled Model)")
    ax.set_title("C. Information Gain from CA3 Feedforward Drive")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Dynamic Fos Co-expression CA1 vs CA3
    ax = axes[1, 1]
    sel = ["Junb", "Egr2", "Arc", "Nr4a1", "Egr1", "Fosb", "Npas4", "Homer1", "Bdnf", "Gria2", "Esr1", "Gper1"]
    csub = coexp[coexp["partner"].isin(sel)].copy()
    csub = csub.set_index("partner").loc[sel].reset_index()
    x = np.arange(len(sel))
    w = 0.37
    ax.bar(x - w/2, csub["r_Fos_CA3"], width=w, color="#2B5C8F", alpha=0.85, label="CA3 (n=46)")
    ax.bar(x + w/2, csub["r_Fos_CA1"], width=w, color="#C0392B", alpha=0.85, label="CA1 (n=45)")
    for i, r in csub.iterrows():
        if r["p_diff"] < 0.05:
            y_pos = max(r["r_Fos_CA3"], r["r_Fos_CA1"]) + 0.04
            ax.text(i, y_pos, "*", ha="center", va="bottom", fontsize=12, fontweight="bold", color="#C0392B")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sel, rotation=30, ha="right")
    ax.set_ylabel("Dynamic Correlation with Fos (Pearson r)")
    ax.set_title("D. Time-Course Fos Co-expression (* p_diff < 0.05)")
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig2_Dynamic_CA3_CA1_ODE_Cascade.png"), dpi=300)
    plt.close()

def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=300)
    reg_df = pd.read_csv(os.path.join(RES_DIR, "m3_human_region_sex_effects.csv"))
    pair_df = pd.read_csv(os.path.join(RES_DIR, "m3_paired_ca3_ca1_coupling.csv"))
    part_df = pd.read_csv(os.path.join(RES_DIR, "m3_ca1_fos_partial_corr_sex.csv"))
    hum = pd.read_csv(os.path.join(RES_DIR, "m3_human_sample_panel.csv"))

    # Panel A: Human CA3 vs CA1 Regional Effect (Cluster-Robust OLS beta)
    ax = axes[0, 0]
    sig_r = reg_df[reg_df["reg_CA3_main_p"] < 0.05].sort_values("reg_CA3_main_beta")
    cols = ["#2B5C8F" if b > 0 else "#C0392B" for b in sig_r["reg_CA3_main_beta"]]
    ax.barh(sig_r["gene"], sig_r["reg_CA3_main_beta"], color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_xlabel("Cluster-Robust β (CA3 vs. CA1, adj. Sex/Diag/Age/PMI)")
    ax.set_title("A. Human Subfield Polarization in GSE29378 (p < 0.05)")
    ax.text(0.03, 0.94, "← Higher in CA1\n(FOS, GPER1, OXTR, NTRK2)", transform=ax.transAxes, fontsize=7.8, color="#C0392B", va="top")
    ax.text(0.97, 0.06, "Higher in CA3 →\n(BDNF, GRIK4, SYN1)", transform=ax.transAxes, fontsize=7.8, color="#2B5C8F", ha="right")

    # Panel B: Human Sex Main Effects & PVALB Region x Sex Interaction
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
    ax.set_xlabel("Effect Size β (Green=Male>, Orange=Female>, Purple=CA3×Male)")
    ax.set_title("B. Human Hippocampal Sex Differences & PVALB Interaction")

    # Panel C: Paired Subject-Level CA3 vs CA1 Coupling (n=30 pairs)
    ax = axes[1, 0]
    p_s = pair_df.sort_values("r_all")
    cols_p = ["#1B9E77" if p < 0.05 else "#AAAAAA" for p in p_s["p_all"]]
    ax.barh(p_s["gene"], p_s["r_all"], color=cols_p, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    for i, row in p_s.iterrows():
        pass
    for idx, (_, row) in enumerate(p_s.iterrows()):
        if row["p_all"] < 0.05:
            ax.text(row["r_all"] + 0.02, idx, f"r={row['r_all']:.2f}", va="center", fontsize=7.8)
    ax.set_xlim(-0.35, 0.88)
    ax.set_xlabel("Within-Subject Paired CA3–CA1 Correlation (n=30)")
    ax.set_title("C. Intrasection CA3–CA1 Coupling vs. ESR1/2 Decoupling")

    # Panel D: Sex-Specific FOS–PGR & FOS–ESR1 Partial Correlations in Human CA1
    ax = axes[1, 1]
    ca1 = hum[hum["region"] == "CA1"].dropna(subset=["age", "pmi"]).copy()
    # Compute residuals for FOS and PGR adjusted for diagnosis, age, pmi within each sex
    for sx, col, mk in [("Female", "#D95F02", "o"), ("Male", "#1B9E77", "^")]:
        sub = ca1[ca1["sex"] == sx].copy()
        X = sm.add_constant(pd.get_dummies(sub[["diagnosis", "age", "pmi"]], drop_first=True).astype(float))
        rfos = sm.OLS(sub["FOS"].astype(float), X).fit().resid
        rpgr = sm.OLS(sub["PGR"].astype(float), X).fit().resid
        r_val, p_val = pearsonr(rpgr, rfos)
        ax.scatter(rpgr, rfos, color=col, marker=mk, s=45, alpha=0.85,
                   label=f"{sx} (n={len(sub)}, r_part={r_val:+.2f}, p={p_val:.4f})")
        m, b = np.polyfit(rpgr, rfos, 1)
        xs = np.linspace(rpgr.min(), rpgr.max(), 50)
        ax.plot(xs, m*xs + b, color=col, lw=1.8)
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("CA1 PGR Expression (cov.-adjusted residual)")
    ax.set_ylabel("CA1 FOS Expression (cov.-adjusted residual)")
    ax.set_title("D. Sex-Divergent CA1 FOS–PGR Coupling (p_diff = 0.0072)")
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig3_Human_Paired_CA3_CA1_Sex_Differences.png"), dpi=300)
    plt.close()

def make_fig4():
    # Cross-species, multi-modal synthesis heatmap
    ish = pd.read_csv(os.path.join(RES_DIR, "allen_ish_ca1_ca3_ratios.csv"))
    kin = pd.read_csv(os.path.join(RES_DIR, "m2_kinetics_summary.csv"))
    reg = pd.read_csv(os.path.join(RES_DIR, "m3_human_region_sex_effects.csv"))
    part = pd.read_csv(os.path.join(RES_DIR, "m3_ca1_fos_partial_corr_sex.csv"))

    # Ortholog pairs (Mouse, Human)
    pairs = [
        ("Fos", "FOS"), ("Fosb", "FOSB"), ("Arc", "ARC"), ("Egr1", "EGR1"),
        ("Homer1", "HOMER1"), ("Nr4a1", "NR4A1"), ("Npas4", "NPAS4"),
        ("Ar", "AR"), ("Esr1", "ESR1"), ("Esr2", "ESR2"), ("Pgr", "PGR"), ("Oxtr", "OXTR"),
        ("Bdnf", "BDNF"), ("Grik4", "GRIK4"), ("Wfs1", "WFS1"), ("Bok", "BOK")
    ]
    rows = []
    for mg, hg in pairs:
        # 1. Mouse Allen ISH log2(CA1sp / CA3sp)
        ish_v = ish.loc[ish["gene"] == mg, "log2_CA1sp_vs_CA3sp"].values
        m_ish = float(ish_v[0]) if len(ish_v) else np.nan
        # 2. Mouse NE dynamic log2(CA1_AUC / CA3_AUC)
        k_row = kin[kin["gene"] == mg]
        if len(k_row):
            a1 = k_row["CA1_auc_pos"].values[0] + 0.1
            a3 = k_row["CA3_auc_pos"].values[0] + 0.1
            m_dyn = float(np.log2(a1 / a3))
        else:
            m_dyn = np.nan
        # 3. Human CA1 vs CA3 (-reg_CA3_main_beta so positive = CA1 enriched, matching Allen!)
        r_row = reg[reg["gene"] == hg]
        h_reg = float(-r_row["reg_CA3_main_beta"].values[0]) if len(r_row) else np.nan
        # 4. Human Sex Effect (Female - Male = -sex_Male_main_beta)
        h_sex = float(-r_row["sex_Male_main_beta"].values[0]) if len(r_row) else np.nan
        rows.append({
            "Gene (Mouse / Human)": f"{mg} / {hg}",
            "Mouse Allen ISH\n(CA1 vs CA3)": m_ish,
            "Mouse NE Dynamics\n(CA1 vs CA3 AUC)": m_dyn,
            "Human Cohort\n(CA1 vs CA3)": h_reg,
            "Human Sex Bias\n(Female vs Male)": h_sex,
        })
    hdf = pd.DataFrame(rows).set_index("Gene (Mouse / Human)")
    # Z-normalize each column for clean visual comparison
    hdf_z = hdf.apply(lambda c: c / (np.nanstd(c) + 1e-9))
    annot_txt = hdf.apply(lambda col: col.map(lambda v: "N.D." if pd.isna(v) else f"{0.0 if abs(v) < 0.005 else v:.2f}"))

    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=300)
    sns.heatmap(hdf_z, annot=annot_txt, fmt="", cmap="RdBu_r", center=0,
                linewidths=0.6, linecolor="white", cbar_kws={"label": "Column-Normalized Effect"}, ax=ax)
    ax.set_title("Cross-Species & Multi-Modal Synthesis Along the CA3–CA1 Axis\n(Positive = CA1-enriched or Female-biased; Negative = CA3-enriched or Male-biased)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig4_CrossSpecies_Multimodal_Synthesis.png"), dpi=300)
    plt.close()

def make_summary_tables():
    # Table 1: Cohorts Overview
    t1 = pd.DataFrame([
        {"Dataset": "Allen Mouse Brain Connectivity Atlas", "Species": "Mus musculus", "Modality": "AAV anterograde tracing (CCFv3)", "Sample Size": "n=84 CA3-involved (56M/28F); n=29 primary CA3 (22M/7F)", "Key Focus": "Macro-scale CA3→CA1 wiring & 3D axonal density"},
        {"Dataset": "Allen Mouse Brain ISH Atlas", "Species": "Mus musculus", "Modality": "In situ hybridization (200 µm CCFv3)", "Sample Size": "n=40 curated genes (105 datasets; 681 CA1 / 418 CA3 voxels)", "Key Focus": "Dorsoventral Fos/IEG vs. steroid-receptor gradients"},
        {"Dataset": "NCBI GEO GSE283483", "Species": "Mus musculus", "Modality": "Time-course bulk RNA-seq", "Sample Size": "n=136 samples (CA1=45, CA3=46, DG=45; 11 time points 0–24 h)", "Key Focus": "Novel-environment Fos/IEG wave kinetics & CA3→CA1 ODE"},
        {"Dataset": "NCBI GEO GSE29378", "Species": "Homo sapiens", "Modality": "Microarray (Illumina GPL6947)", "Sample Size": "n=63 paired CA1/CA3 (38M/25F; 30 paired subjects; AD & Control)", "Key Focus": "Human subfield conservation & sex-specific FOS–PGR/ESR1 coupling"},
    ])
    t1.to_csv(os.path.join(RES_DIR, "Table1_Study_Cohorts.csv"), index=False)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_summary_tables()
    print("All 4 figures and Table 1 saved successfully in", RES_DIR)
