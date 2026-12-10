import gzip
import io
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_ind, mannwhitneyu, norm
import statsmodels.api as sm
import statsmodels.formula.api as smf

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
RES_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/results"

def load_gse29378():
    mat_path = os.path.join(DATA_DIR, "GSE29378_series_matrix.txt.gz")
    gpl_path = os.path.join(DATA_DIR, "GPL6947.annot.gz")
    probe_to_gene = {}
    with gzip.open(gpl_path, "rt", encoding="utf-8", errors="replace") as f:
        in_table, header = False, None
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_table = True; continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                parts = line.split("\t")
                if header is None:
                    header = parts
                    id_idx, sym_idx = header.index("ID"), header.index("Gene symbol")
                elif len(parts) > max(id_idx, sym_idx):
                    sym = parts[sym_idx].strip()
                    if sym:
                        probe_to_gene[parts[id_idx]] = sym.split("///")[0].strip()

    meta, table_lines, in_table = {}, [], False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_table = True; continue
            if s.startswith("!series_matrix_table_end"):
                break
            if not in_table:
                if s.startswith("!Sample_geo_accession\t"):
                    meta["gsm"] = [x.strip('"') for x in s.split("\t")[1:]]
                elif s.startswith("!Sample_title\t"):
                    meta["title"] = [x.strip('"') for x in s.split("\t")[1:]]
                elif s.startswith("!Sample_characteristics_ch1\t"):
                    vals = [x.strip('"') for x in s.split("\t")[1:]]
                    key = vals[0].split(":")[0].strip()
                    meta[key] = [v.split(":", 1)[1].strip() if ":" in v else v for v in vals]
            else:
                table_lines.append(s)

    expr = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [c.strip('"') for c in expr.columns]
    meta["diagnosis"] = [t.split(" - ")[0].strip() for t in meta["title"]]
    meta_df = pd.DataFrame(meta)
    meta_df["age"] = pd.to_numeric(meta_df["age(years)"], errors="coerce")
    meta_df["pmi"] = pd.to_numeric(meta_df["postmorteminterval(hours)"], errors="coerce")
    meta_df["region"] = meta_df["regioninhippocampus"]
    meta_df["sex"] = meta_df["gender"]

    # Check scale of expr (raw Illumina intensity vs log2)
    print("Expr raw min/median/max:", expr.values.min(), np.median(expr.values), expr.values.max())
    # If values > 50, apply log2(x) (standard Illumina quantile/norm intensity -> log2)
    if np.median(expr.values) > 50:
        expr_log = np.log2(np.maximum(expr, 1.0))
    else:
        expr_log = expr.copy()

    expr_log["gene"] = expr_log.index.map(probe_to_gene)
    expr_log = expr_log.dropna(subset=["gene"])
    expr_log["mean_v"] = expr_log.drop(columns=["gene"]).mean(axis=1)
    gene_df = expr_log.sort_values("mean_v", ascending=False).drop_duplicates("gene").set_index("gene").drop(columns=["mean_v"])
    return meta_df, gene_df

def run_module3():
    meta_df, gene_df = load_gse29378()
    print("Human gene matrix shape:", gene_df.shape)

    # Curated orthologous gene panel
    panel = [
        "FOS", "FOSB", "FOSL2", "ARC", "EGR1", "EGR2", "NPAS4", "NR4A1", "HOMER1", "JUN", "JUNB",
        "AR", "ESR1", "ESR2", "GPER1", "PGR", "CYP19A1", "OXTR",
        "BDNF", "NTRK2", "GRIN1", "GRIN2A", "GRIN2B", "GRIA1", "GRIA2", "GRIK4", "CAMK2A", "DLG4", "SYN1",
        "WFS1", "BOK", "CACNA1C", "GAD1", "PVALB", "SST", "VIP", "MAPK1", "CREB1"
    ]
    panel_avail = [g for g in panel if g in gene_df.index]
    print("Panel available in human GSE29378:", len(panel_avail), panel_avail)

    # Build sample-level table for panel + IEG composite z-score
    sub_expr = gene_df.loc[panel_avail, meta_df["gsm"]].T.reset_index().rename(columns={"index": "gsm"})
    df = meta_df.merge(sub_expr, on="gsm")
    ieg_genes = [g for g in ["FOS", "FOSB", "ARC", "EGR1", "NR4A1", "JUNB"] if g in df.columns]
    df["IEG_score"] = df[ieg_genes].apply(lambda s: (s - s.mean()) / s.std()).mean(axis=1)
    df.to_csv(os.path.join(RES_DIR, "m3_human_sample_panel.csv"), index=False)

    # 1. Mixed/Clustered OLS: Gene ~ Region * Sex + Diagnosis + Age + PMI (clustered by subjectnumber)
    print("\n=== MODULE 3A: Human Region (CA1 vs CA3) x Sex Interaction (Cluster-Robust SE by Subject) ===")
    int_rows = []
    for g in panel_avail + ["IEG_score"]:
        d = df.dropna(subset=[g, "age", "pmi", "region", "sex", "diagnosis"]).copy()
        mod = smf.ols(f"{g} ~ C(region) * C(sex) + C(diagnosis) + age + pmi", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["subjectnumber"]}
        )
        # Also test Region + Sex + Diagnosis + Age + PMI main effects
        mod_main = smf.ols(f"{g} ~ C(region) + C(sex) + C(diagnosis) + age + pmi", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["subjectnumber"]}
        )
        # Region effect within Female and within Male separately
        df_f = d[d["sex"] == "Female"]
        df_m = d[d["sex"] == "Male"]
        mod_f = smf.ols(f"{g} ~ C(region) + C(diagnosis) + age + pmi", data=df_f).fit(
            cov_type="cluster", cov_kwds={"groups": df_f["subjectnumber"]}
        )
        mod_m = smf.ols(f"{g} ~ C(region) + C(diagnosis) + age + pmi", data=df_m).fit(
            cov_type="cluster", cov_kwds={"groups": df_m["subjectnumber"]}
        )
        int_rows.append({
            "gene": g,
            "reg_CA3_main_beta": mod_main.params.get("C(region)[T.CA3]", np.nan),
            "reg_CA3_main_p": mod_main.pvalues.get("C(region)[T.CA3]", np.nan),
            "sex_Male_main_beta": mod_main.params.get("C(sex)[T.Male]", np.nan),
            "sex_Male_main_p": mod_main.pvalues.get("C(sex)[T.Male]", np.nan),
            "diag_Ctrl_main_beta": mod_main.params.get("C(diagnosis)[T.Control]", np.nan),
            "diag_Ctrl_main_p": mod_main.pvalues.get("C(diagnosis)[T.Control]", np.nan),
            "reg_x_sex_beta": mod.params.get("C(region)[T.CA3]:C(sex)[T.Male]", np.nan),
            "reg_x_sex_p": mod.pvalues.get("C(region)[T.CA3]:C(sex)[T.Male]", np.nan),
            "CA3_vs_CA1_Female_beta": mod_f.params.get("C(region)[T.CA3]", np.nan),
            "CA3_vs_CA1_Female_p": mod_f.pvalues.get("C(region)[T.CA3]", np.nan),
            "CA3_vs_CA1_Male_beta": mod_m.params.get("C(region)[T.CA3]", np.nan),
            "CA3_vs_CA1_Male_p": mod_m.pvalues.get("C(region)[T.CA3]", np.nan),
        })
    idf = pd.DataFrame(int_rows)
    idf.to_csv(os.path.join(RES_DIR, "m3_human_region_sex_effects.csv"), index=False)
    print(idf[idf["reg_CA3_main_p"] < 0.05][["gene", "reg_CA3_main_beta", "reg_CA3_main_p", "sex_Male_main_beta", "sex_Male_main_p", "reg_x_sex_p"]].round(4).to_string(index=False))
    print("\nGenes with Sex main effect OR Region x Sex interaction (p < 0.10):")
    sig_sex = idf[(idf["sex_Male_main_p"] < 0.10) | (idf["reg_x_sex_p"] < 0.10)]
    print(sig_sex[["gene", "sex_Male_main_beta", "sex_Male_main_p", "reg_x_sex_beta", "reg_x_sex_p", "CA3_vs_CA1_Female_beta", "CA3_vs_CA1_Male_beta"]].round(4).to_string(index=False))

    # 2. Paired Subject-Level CA3 -> CA1 Coupling (within same brain section!)
    print("\n=== MODULE 3B: Paired Subject-Level CA3 -> CA1 Coupling by Sex ===")
    ca1_df = df[df["region"] == "CA1"].set_index("subjectnumber")
    ca3_df = df[df["region"] == "CA3"].set_index("subjectnumber")
    common_subj = ca1_df.index.intersection(ca3_df.index)
    print(f"Paired subjects with BOTH CA1 and CA3 from same section: {len(common_subj)}")
    p_rows = []
    for g in ["FOS", "IEG_score", "ARC", "EGR1", "BDNF", "AR", "ESR1", "ESR2", "GRIN2B", "HOMER1"]:
        if g not in df.columns:
            continue
        x_ca3 = ca3_df.loc[common_subj, g].astype(float)
        y_ca1 = ca1_df.loc[common_subj, g].astype(float)
        sx = ca1_df.loc[common_subj, "sex"]
        dx = ca1_df.loc[common_subj, "diagnosis"]
        r_all, p_all = pearsonr(x_ca3, y_ca1)
        r_m, p_m = pearsonr(x_ca3[sx == "Male"], y_ca1[sx == "Male"])
        r_f, p_f = pearsonr(x_ca3[sx == "Female"], y_ca1[sx == "Female"])
        # Test interaction CA3_g * Sex -> CA1_g
        tmp = pd.DataFrame({"ca1": y_ca1, "ca3": x_ca3, "sex": sx, "diag": dx, "age": ca1_df.loc[common_subj, "age"]})
        mod_p = smf.ols("ca1 ~ ca3 * C(sex) + C(diag) + age", data=tmp).fit()
        p_rows.append({
            "gene": g,
            "n_pairs": len(common_subj),
            "r_all": r_all, "p_all": p_all,
            "r_Male": r_m, "p_Male": p_m,
            "r_Female": r_f, "p_Female": p_f,
            "ca3_x_sex_p": mod_p.pvalues.get("ca3:C(sex)[T.Male]", np.nan)
        })
    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(os.path.join(RES_DIR, "m3_paired_ca3_ca1_coupling.csv"), index=False)
    print(pdf.round(4).to_string(index=False))

    # 3. Genome-wide Sex-Differential FOS Co-expression Network in Human CA1 & CA3
    print("\n=== MODULE 3C: Sex-Differential FOS Co-expression (Curated Panel + Genome-Wide) ===")
    # Panel Fisher z-test Male vs Female in CA1 and CA3 separately and pooled
    net_rows = []
    for reg_lbl, sub_m in [("Pooled_CA1_CA3", df), ("CA1_only", df[df["region"]=="CA1"]), ("CA3_only", df[df["region"]=="CA3"])]:
        m_sub = sub_m[sub_m["sex"] == "Male"]
        f_sub = sub_m[sub_m["sex"] == "Female"]
        for g in panel_avail:
            if g == "FOS":
                continue
            rm, pm = pearsonr(m_sub["FOS"], m_sub[g])
            rf, pf = pearsonr(f_sub["FOS"], f_sub[g])
            zm = np.arctanh(np.clip(rm, -0.999, 0.999))
            zf = np.arctanh(np.clip(rf, -0.999, 0.999))
            se = np.sqrt(1/(len(m_sub)-3) + 1/(len(f_sub)-3))
            z_diff = (zf - zm) / se
            p_diff = 2 * (1 - norm.cdf(abs(z_diff)))
            net_rows.append({
                "subset": reg_lbl, "partner": g,
                "n_M": len(m_sub), "n_F": len(f_sub),
                "r_Male": rm, "p_Male": pm,
                "r_Female": rf, "p_Female": pf,
                "z_F_minus_M": z_diff, "p_diff": p_diff
            })
    ndf = pd.DataFrame(net_rows)
    ndf.to_csv(os.path.join(RES_DIR, "m3_fos_sex_diff_coexpression_panel.csv"), index=False)
    print("Top Sex-Differential FOS Co-expression Partners (Pooled CA1+CA3, p_diff < 0.05):")
    print(ndf[(ndf["subset"]=="Pooled_CA1_CA3") & (ndf["p_diff"] < 0.05)].sort_values("p_diff")[["partner", "r_Female", "r_Male", "z_F_minus_M", "p_diff"]].round(4).to_string(index=False))
    print("\nTop Sex-Differential FOS Partners in CA1_only (p_diff < 0.05):")
    print(ndf[(ndf["subset"]=="CA1_only") & (ndf["p_diff"] < 0.05)].sort_values("p_diff")[["partner", "r_Female", "r_Male", "z_F_minus_M", "p_diff"]].round(4).to_string(index=False))
    print("\nTop Sex-Differential FOS Partners in CA3_only (p_diff < 0.05):")
    print(ndf[(ndf["subset"]=="CA3_only") & (ndf["p_diff"] < 0.05)].sort_values("p_diff")[["partner", "r_Female", "r_Male", "z_F_minus_M", "p_diff"]].round(4).to_string(index=False))

    # Genome-wide scan of FOS sex-differential partners across all 19,609 genes (Pooled, adjusted or vectorized)
    m_gsms = meta_df[meta_df["sex"] == "Male"]["gsm"].tolist()
    f_gsms = meta_df[meta_df["sex"] == "Female"]["gsm"].tolist()
    Xm = gene_df[m_gsms].values
    Xf = gene_df[f_gsms].values
    fos_idx = gene_df.index.get_loc("FOS")
    def corr_with_row(mat, row_idx):
        v = mat[row_idx]
        vc = v - v.mean()
        mc = mat - mat.mean(axis=1, keepdims=True)
        num = mc @ vc
        den = np.sqrt((mc**2).sum(axis=1) * (vc**2).sum())
        return np.divide(num, den, out=np.zeros_like(num), where=den>0)
    r_m_all = corr_with_row(Xm, fos_idx)
    r_f_all = corr_with_row(Xf, fos_idx)
    zm_all = np.arctanh(np.clip(r_m_all, -0.999, 0.999))
    zf_all = np.arctanh(np.clip(r_f_all, -0.999, 0.999))
    se_all = np.sqrt(1/(len(m_gsms)-3) + 1/(len(f_gsms)-3))
    z_diff_all = (zf_all - zm_all) / se_all
    p_diff_all = 2 * (1 - norm.cdf(abs(z_diff_all)))
    from statsmodels.stats.multitest import multipletests
    _, fdr_all, _, _ = multipletests(p_diff_all, method="fdr_bh")
    gw_df = pd.DataFrame({
        "gene": gene_df.index,
        "r_Female": r_f_all,
        "r_Male": r_m_all,
        "z_F_minus_M": z_diff_all,
        "p_diff": p_diff_all,
        "fdr": fdr_all
    }).sort_values("p_diff")
    gw_df = gw_df[gw_df["gene"] != "FOS"]
    gw_df.to_csv(os.path.join(RES_DIR, "m3_genomewide_fos_sex_diff.csv"), index=False)
    print(f"\nGenome-wide FOS sex-differential partners: {(gw_df['p_diff'] < 0.01).sum()} at p<0.01, {(gw_df['fdr'] < 0.1).sum()} at FDR<0.10")
    print("Top 15 genome-wide sex-differential FOS partners:")
    print(gw_df.head(15).round(4).to_string(index=False))

if __name__ == "__main__":
    run_module3()
