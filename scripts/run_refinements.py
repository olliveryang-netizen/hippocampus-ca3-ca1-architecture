import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr, norm
import statsmodels.api as sm
import statsmodels.formula.api as smf

RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"

def refine_module1_dv_strata():
    print("=== REFINEMENT 1: Allen CA1 Dorsal vs Ventral Strata Coupling ===")
    vdf = pd.read_csv(os.path.join(RES_DIR, "m1_ca1_ipsi_voxels.csv"))
    # Dorsal vs Ventral split by median DV coordinate (smaller dv = more dorsal in CCFv3 RAI: AP, DV=superior->inferior, LR)
    # Wait: verify DV orientation using Wfs1 (dorsal enriched) vs Esr1 (ventral enriched)
    r_wfs1, _ = spearmanr(vdf["dv"], vdf["Wfs1"])
    sub_e = vdf[["dv", "Esr1"]].dropna()
    r_esr1, _ = spearmanr(sub_e["dv"], sub_e["Esr1"])
    print(f"Orientation check: dv vs Wfs1 r={r_wfs1:.3f}, dv vs Esr1 r={r_esr1:.3f}")
    # Since Wfs1 is negative with dv and Esr1 positive with dv, smaller dv = Dorsal, larger dv = Ventral!
    dv_med = vdf["dv"].median()
    vdf["stratum"] = np.where(vdf["dv"] <= dv_med, "Dorsal_CA1", "Ventral_CA1")
    rows = []
    for st in ["Dorsal_CA1", "Ventral_CA1"]:
        sub = vdf[vdf["stratum"] == st]
        for g in ["Fos", "Egr1", "Arc", "Homer1", "Wfs1", "Bdnf", "Ar", "Esr1", "Esr2"]:
            d = sub[["conn_F_Grik4", "conn_M_Grik4", g]].dropna()
            rf, pf = spearmanr(d["conn_F_Grik4"], d[g])
            rm, pm = spearmanr(d["conn_M_Grik4"], d[g])
            rows.append({
                "stratum": st, "gene": g, "n": len(d),
                "mean_expr": d[g].mean(),
                "r_F_Grik4": rf, "p_F_Grik4": pf,
                "r_M_Grik4": rm, "p_M_Grik4": pm,
            })
    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(RES_DIR, "m1_ca1_dv_strata.csv"), index=False)
    print(sdf.round(4).to_string(index=False))

def refine_module2_ode():
    print("\n=== REFINEMENT 2: Non-negative Coupled ODE (CA3 -> CA1) ===")
    tdf = pd.read_csv(os.path.join(RES_DIR, "m2_timecourse_summary.csv"))
    ode_rows = []
    for g in ["Fos", "Fosb", "Arc", "Egr1", "Npas4", "Nr4a1", "Homer1", "Bdnf"]:
        sub3 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA3")].sort_values("hours")
        sub1 = tdf[(tdf["gene"] == g) & (tdf["region"] == "CA1")].sort_values("hours")
        t_obs = sub3["hours"].values
        y3 = sub3["log2fc_vs_HC"].values
        y1 = sub1["log2fc_vs_HC"].values

        t_fine = np.arange(0.0, 24.0 + 1e-9, 0.05)
        y3_fine = np.interp(t_fine, t_obs, y3)
        obs_idx = [int(round(t / 0.05)) for t in t_obs]

        def sim_model(params, coupled=False):
            b1 = np.exp(params[0])
            k1 = np.exp(params[1])
            tau_u = np.exp(params[2])
            alpha = np.exp(params[3]) if coupled else 0.0
            y = np.zeros_like(t_fine)
            for i in range(1, len(t_fine)):
                u = np.exp(-t_fine[i-1] / tau_u)
                dy = b1 * u + alpha * y3_fine[i-1] - k1 * y[i-1]
                y[i] = y[i-1] + 0.05 * dy
            return y[obs_idx]

        def loss_fn(params, coupled=False):
            pred = sim_model(params, coupled=coupled)
            return float(np.sum((pred - y1) ** 2))

        res0 = minimize(loss_fn, x0=[0.5, -0.3, -0.7], args=(False,), method="Nelder-Mead", options={"maxiter": 5000})
        best1 = None
        for a0 in [-2.0, -0.5, 0.5, 1.5]:
            r1 = minimize(loss_fn, x0=[res0.x[0], res0.x[1], res0.x[2], a0], args=(True,), method="Nelder-Mead", options={"maxiter": 6000})
            if best1 is None or r1.fun < best1.fun:
                best1 = r1
        n = len(t_obs)
        rss0, rss1 = res0.fun, best1.fun
        aic0 = n * np.log(rss0 / n + 1e-12) + 2 * 3
        aic1 = n * np.log(rss1 / n + 1e-12) + 2 * 4
        ss_tot = np.sum((y1 - np.mean(y1)) ** 2)
        ode_rows.append({
            "gene": g,
            "uncoupled_R2": 1.0 - rss0 / ss_tot,
            "coupled_R2": 1.0 - rss1 / ss_tot,
            "delta_AIC": aic0 - aic1,
            "alpha_pos": float(np.exp(best1.x[3])),
            "k1_coupled": float(np.exp(best1.x[1])),
            "b1_coupled": float(np.exp(best1.x[0])),
            "tau_u_coupled": float(np.exp(best1.x[2])),
        })
    odf = pd.DataFrame(ode_rows)
    odf.to_csv(os.path.join(RES_DIR, "m2_ode_coupling_nonneg.csv"), index=False)
    print(odf.round(4).to_string(index=False))

def refine_module3_covariates():
    print("\n=== REFINEMENT 3: Human CA1 FOS Co-expression (Partial Corr & Cross-Region Sex Moderation) ===")
    df = pd.read_csv(os.path.join(RES_DIR, "m3_human_sample_panel.csv"))
    ca1 = df[df["region"] == "CA1"].dropna(subset=["age", "pmi"]).copy()

    # Partial correlation of FOS with ESR1, PGR, FOSL2, AR, BDNF, CREB1 controlling for diagnosis, age, pmi
    rows = []
    for g in ["ESR1", "PGR", "FOSL2", "AR", "ESR2", "GPER1", "BDNF", "CREB1", "PVALB"]:
        res_sex = {}
        for sx in ["Female", "Male"]:
            sub = ca1[ca1["sex"] == sx].copy()
            X = sm.add_constant(pd.get_dummies(sub[["diagnosis", "age", "pmi"]], drop_first=True).astype(float))
            r_fos = sm.OLS(sub["FOS"].astype(float), X).fit().resid
            r_g = sm.OLS(sub[g].astype(float), X).fit().resid
            r_p, p_p = pearsonr(r_fos, r_g)
            res_sex[sx] = (len(sub), r_p, p_p)
        n_f, rf, pf = res_sex["Female"]
        n_m, rm, pm = res_sex["Male"]
        # Partial correlation df reduction by 3 covariates
        se = np.sqrt(1/(n_f - 6) + 1/(n_m - 6))
        z_diff = (np.arctanh(np.clip(rf, -0.999, 0.999)) - np.arctanh(np.clip(rm, -0.999, 0.999))) / se
        p_diff = 2 * (1 - norm.cdf(abs(z_diff)))
        rows.append({
            "partner": g,
            "n_F": n_f, "r_part_F": rf, "p_part_F": pf,
            "n_M": n_m, "r_part_M": rm, "p_part_M": pm,
            "z_F_minus_M": z_diff, "p_diff": p_diff
        })
    pdf = pd.DataFrame(rows).sort_values("p_diff")
    pdf.to_csv(os.path.join(RES_DIR, "m3_ca1_fos_partial_corr_sex.csv"), index=False)
    print("CA1 FOS Partial Correlations (adjusted for Diagnosis, Age, PMI):")
    print(pdf.round(4).to_string(index=False))

    # Cross-region CA3 predictor -> CA1 FOS moderated by Sex (adjusted for diagnosis + age + pmi)
    ca1_i = df[df["region"] == "CA1"].set_index("subjectnumber")
    ca3_i = df[df["region"] == "CA3"].set_index("subjectnumber")
    common = ca1_i.index.intersection(ca3_i.index)
    print("\nCross-Region CA3 Predictor -> CA1 FOS Interaction with Sex (n=30 pairs):")
    cross_rows = []
    for pred_g in ["FOS", "BDNF", "GRIK4", "ESR1", "PGR", "AR", "PVALB", "CREB1"]:
        tmp = pd.DataFrame({
            "ca1_fos": ca1_i.loc[common, "FOS"].astype(float),
            "ca3_pred": ca3_i.loc[common, pred_g].astype(float),
            "sex": ca1_i.loc[common, "sex"],
            "diag": ca1_i.loc[common, "diagnosis"],
            "age": ca1_i.loc[common, "age"].astype(float),
            "pmi": ca1_i.loc[common, "pmi"].astype(float),
        }).dropna()
        mod = smf.ols("ca1_fos ~ ca3_pred * C(sex) + C(diag) + age + pmi", data=tmp).fit()
        rf, pf = pearsonr(tmp[tmp["sex"]=="Female"]["ca3_pred"], tmp[tmp["sex"]=="Female"]["ca1_fos"])
        rm, pm = pearsonr(tmp[tmp["sex"]=="Male"]["ca3_pred"], tmp[tmp["sex"]=="Male"]["ca1_fos"])
        cross_rows.append({
            "ca3_predictor": pred_g,
            "r_Female": rf, "p_Female": pf,
            "r_Male": rm, "p_Male": pm,
            "main_beta": mod.params.get("ca3_pred", np.nan),
            "main_p": mod.pvalues.get("ca3_pred", np.nan),
            "inter_sex_beta": mod.params.get("ca3_pred:C(sex)[T.Male]", np.nan),
            "inter_sex_p": mod.pvalues.get("ca3_pred:C(sex)[T.Male]", np.nan),
        })
    cdf = pd.DataFrame(cross_rows)
    cdf.to_csv(os.path.join(RES_DIR, "m3_cross_region_ca3_to_ca1_fos.csv"), index=False)
    print(cdf.round(4).to_string(index=False))

if __name__ == "__main__":
    refine_module1_dv_strata()
    refine_module2_ode()
    refine_module3_covariates()
