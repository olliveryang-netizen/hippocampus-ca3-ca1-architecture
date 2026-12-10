import gzip
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import shapiro
from statsmodels.stats.stattools import durbin_watson

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"
rng = np.random.default_rng(42)

# Check exact 6h samples in GSE283483 series matrix vs count matrix
with gzip.open(os.path.join(DATA_DIR, "GSE283483_series_matrix.txt.gz"), "rt", encoding="utf-8", errors="replace") as f:
    titles, treats = [], []
    for line in f:
        if line.startswith("!Sample_title\t"):
            titles = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1\t") and "treatment:" in line:
            treats = [x.strip('"').replace("treatment: ", "") for x in line.rstrip("\r\n").split("\t")[1:]]
for ti, tr in zip(titles, treats):
    if "6h" in ti or "6 h" in tr or "5.5 h" in tr:
        print(f"  title={ti:18s} | treatment={tr}")

# Re-run ODE with exact stable step (dt=0.01 h and k1 <= 10, alpha <= 15)
cnt_path = os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz")
df = pd.read_csv(cnt_path, sep="\t")
sample_cols = [c for c in df.columns if c.startswith("CA1_") or c.startswith("CA3_")]
df_sub = df[["gene.name"] + sample_cols].dropna(subset=["gene.name"]).groupby("gene.name")[sample_cols].sum()
log_cpm = np.log2(df_sub.div(df_sub.sum(axis=0), axis=1) * 1e6 + 1.0)
tp_hours = {"HC": 0.0, "0.25h": 0.25, "0.5h": 0.5, "1h": 1.0, "1.5h": 1.5, "2h": 2.0, "4h": 4.0, "6h": 6.0, "8h": 8.0, "18h": 18.0, "24h": 24.0}
meta = pd.DataFrame([{"sample": c, "region": c.split("_")[0], "tp": c.split("_")[1], "hours": tp_hours[c.split("_")[1]]} for c in sample_cols])

t_obs = np.array(sorted(meta["hours"].unique()))
dt = 0.01
t_fine = np.arange(0.0, 24.0 + 1e-9, dt)
obs_idx = [int(round(t / dt)) for t in t_obs]

def fit_ode_stable(y3, y1, coupled=True, omit_idx=None):
    y3_fine = np.interp(t_fine, t_obs, y3)
    fit_mask = np.ones(len(t_obs), dtype=bool)
    if omit_idx is not None:
        fit_mask[omit_idx] = False
    def sim(params):
        b1 = 25.0 / (1.0 + np.exp(-params[0]))
        k1 = 0.05 + 9.95 / (1.0 + np.exp(-params[1]))
        tau_u = 0.05 + 9.95 / (1.0 + np.exp(-params[2]))
        alpha = (15.0 / (1.0 + np.exp(-params[3]))) if coupled else 0.0
        decay = np.exp(-k1 * dt)
        drive = b1 * np.exp(-t_fine[:-1] / tau_u) + alpha * y3_fine[:-1]
        inp = (drive / k1) * (1.0 - decay)
        y_rest = lfilter([1.0], [1.0, -decay], inp)
        y = np.concatenate([[0.0], y_rest])
        return y[obs_idx], (b1, k1, tau_u, alpha)

    def loss(params):
        p, _ = sim(params)
        return float(np.sum((p[fit_mask] - y1[fit_mask])**2))

    starts = [[-1.5, -1.5, -1.5, -2.5], [0.0, -0.5, -1.5, -0.5]] if coupled else [[-1.5, -1.5, -1.5]]
    best = None
    rss_list = []
    for s in starts:
        res = minimize(loss, x0=s, method="Nelder-Mead", options={"maxiter": 1500})
        rss_list.append(res.fun)
        if best is None or res.fun < best.fun:
            best = res
    pred, p_vals = sim(best.x)
    return best, pred, p_vals, rss_list

rows = []
for g in ["Fos", "Fosb", "Arc", "Egr1", "Npas4", "Nr4a1", "Homer1", "Bdnf"]:
    d = meta.copy()
    d["expr"] = log_cpm.loc[g, d["sample"]].values
    y3_mean = np.array([d[(d["region"]=="CA3") & (d["hours"]==h)]["expr"].mean() for h in t_obs]); y3_mean -= y3_mean[0]
    y1_mean = np.array([d[(d["region"]=="CA1") & (d["hours"]==h)]["expr"].mean() for h in t_obs]); y1_mean -= y1_mean[0]

    r0, p0, pv0, _ = fit_ode_stable(y3_mean, y1_mean, coupled=False)
    r1, p1, pv1, rss_starts = fit_ode_stable(y3_mean, y1_mean, coupled=True)
    n = len(t_obs)
    ss_tot = np.sum((y1_mean - y1_mean.mean())**2)
    aic0 = n*np.log(r0.fun/n + 1e-12) + 6
    aic1 = n*np.log(r1.fun/n + 1e-12) + 8
    res0, res1 = y1_mean - p0, y1_mean - p1

    # LOOCV on post-HC points k=1..10
    e0, e1 = [], []
    for k in range(1, n):
        _, p0k, _, _ = fit_ode_stable(y3_mean, y1_mean, coupled=False, omit_idx=k)
        _, p1k, _, _ = fit_ode_stable(y3_mean, y1_mean, coupled=True, omit_idx=k)
        e0.append((y1_mean[k] - p0k[k])**2)
        e1.append((y1_mean[k] - p1k[k])**2)
    ss_cv = np.sum((y1_mean[1:] - y1_mean[1:].mean())**2)

    # Bootstrap 95% CI (n=100)
    g3 = {h: d[(d["region"]=="CA3") & (d["hours"]==h)]["expr"].values for h in t_obs}
    g1 = {h: d[(d["region"]=="CA1") & (d["hours"]==h)]["expr"].values for h in t_obs}
    b_alphas, b_daics = [], []
    for _ in range(100):
        by3 = np.array([np.mean(rng.choice(g3[h], size=len(g3[h]), replace=True)) for h in t_obs]); by3 -= by3[0]
        by1 = np.array([np.mean(rng.choice(g1[h], size=len(g1[h]), replace=True)) for h in t_obs]); by1 -= by1[0]
        rb0, _, _, _ = fit_ode_stable(by3, by1, coupled=False)
        rb1, _, pvb1, _ = fit_ode_stable(by3, by1, coupled=True)
        b_alphas.append(pvb1[3])
        b_daics.append((n*np.log(rb0.fun/n + 1e-12) + 6) - (n*np.log(rb1.fun/n + 1e-12) + 8))

    rows.append({
        "gene": g,
        "R2_unc": 1 - r0.fun/ss_tot, "R2_cpl": 1 - r1.fun/ss_tot,
        "delta_AIC": aic0 - aic1,
        "loocv_R2_unc": 1 - np.sum(e0)/ss_cv, "loocv_R2_cpl": 1 - np.sum(e1)/ss_cv,
        "loocv_RMSE_unc": np.sqrt(np.mean(e0)), "loocv_RMSE_cpl": np.sqrt(np.mean(e1)),
        "dw_cpl": durbin_watson(res1), "shapiro_p_cpl": shapiro(res1)[1],
        "b1": pv1[0], "k1": pv1[1], "tau_u": pv1[2], "alpha": pv1[3],
        "alpha_ci_lo": np.percentile(b_alphas, 2.5), "alpha_ci_hi": np.percentile(b_alphas, 97.5),
        "daic_ci_lo": np.percentile(b_daics, 2.5), "daic_ci_hi": np.percentile(b_daics, 97.5),
        "multistart_rss_std": np.std(rss_starts),
    })

odf = pd.DataFrame(rows)
odf.to_csv(os.path.join(RES_DIR, "rev_m2_ode_stable_diagnostics.csv"), index=False)
print("\n=== Stable ODE Diagnostics ===")
print(odf.round(4).to_string(index=False))
