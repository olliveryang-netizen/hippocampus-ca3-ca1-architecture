import os
import re
import pandas as pd
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex"
MS_DIR = os.path.join(BASE_DIR, "manuscript")
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")

def clean_latex_to_unicode(text):
    """Convert inline LaTeX math into clean Unicode academic text for Word."""
    # Remove $...$ wrappers and map common symbols
    repls = [
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\mathrm\{([^}]*)\}", r"\1"),
        (r"\\log_2", "log2"),
        (r"\\Delta\\text\{AIC\}", "ΔAIC"),
        (r"\\Delta", "Δ"),
        (r"\\alpha", "α"),
        (r"\\beta", "β"),
        (r"\\delta", "δ"),
        (r"\\rho", "ρ"),
        (r"\\tau_u", "τ_u"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\times", "×"),
        (r"\\to", "→"),
        (r"\\in", "∈"),
        (r"\\pm", "±"),
        (r"\\max", "max"),
        (r"\\int_0\^\{24\}", "∫₀²⁴"),
        (r"\\sqrt\{([^}]*)\}", r"√(\1)"),
        (r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)"),
        (r"\\,", " "),
        (r"\\\$", "$"),
        (r"\^2", "²"),
        (r"\^\{-([0-9]+)\}", r"⁻\1"),
    ]
    def clean_math(m):
        s = m.group(1)
        for pat, rep in repls:
            s = re.sub(pat, rep, s)
        s = s.replace("{", "").replace("}", "")
        return s

    text = re.sub(r"\$([^$]+)\$", clean_math, text)
    text = text.replace("\\$", "$")
    return text

def add_formatted_runs(p, text, font_name="Times New Roman", font_size=11.5, default_color=None):
    """Parse **bold**, *italic*, and `code` into clean Word runs."""
    text = clean_latex_to_unicode(text)
    # Tokenize **...**, *...*, `...`
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            if default_color:
                r.font.color.rgb = default_color
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle *italic* nested inside **bold** if any
            sub_p = re.compile(r"(\*[^*]+\*)")
            spos = 0
            for sm in sub_p.finditer(inner):
                if sm.start() > spos:
                    r = p.add_run(inner[spos:sm.start()])
                    r.bold = True
                    r.font.name = font_name
                    r.font.size = Pt(font_size)
                sr = p.add_run(sm.group(0)[1:-1])
                sr.bold = True
                sr.italic = True
                sr.font.name = font_name
                sr.font.size = Pt(font_size)
                spos = sm.end()
            if spos < len(inner):
                r = p.add_run(inner[spos:])
                r.bold = True
                r.font.name = font_name
                r.font.size = Pt(font_size)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.font.name = font_name
            r.font.size = Pt(font_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas" if font_name == "Times New Roman" else font_name
            r.font.size = Pt(font_size - 0.5)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = font_name
        r.font.size = Pt(font_size)
        if default_color:
            r.font.color.rgb = default_color

def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def set_academic_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

def add_df_table(doc, df, caption, font_name="Times New Roman", font_size=9.5):
    cp = doc.add_paragraph()
    cp.paragraph_format.space_before = Pt(10)
    cp.paragraph_format.space_after = Pt(4)
    add_formatted_runs(cp, f"**{caption}**", font_name=font_name, font_size=10.5)

    table = doc.add_table(rows=1 + len(df), cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_academic_table_borders(table)

    # Header
    hdr_cells = table.rows[0].cells
    for j, col in enumerate(df.columns):
        set_cell_shading(hdr_cells[j], "EAEFF5")
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(col))
        r.bold = True
        r.font.name = font_name
        r.font.size = Pt(font_size)

    # Rows
    for i, (_, row) in enumerate(df.iterrows()):
        cells = table.rows[i + 1].cells
        for j, col in enumerate(df.columns):
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            val = row[col]
            txt = f"{val:.4f}" if isinstance(val, float) else str(val)
            r = p.add_run(txt)
            r.font.name = font_name
            r.font.size = Pt(font_size)

def md_to_docx(md_path, docx_path, font_name="Times New Roman", is_manuscript=False):
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s == "---":
            continue
        # Remove markdown link syntax [text](file://...) -> text
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)

        if s.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            if is_manuscript:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_formatted_runs(p, f"**{s[2:].strip()}**", font_name=font_name, font_size=15)
        elif s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, f"**{s[3:].strip()}**", font_name=font_name, font_size=13)
        elif s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, f"**{s[4:].strip()}**", font_name=font_name, font_size=11.5)
        elif s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, s[2:].strip(), font_name=font_name, font_size=11)
        elif s.startswith("* ") or s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35 if is_manuscript else 1.15
            add_formatted_runs(p, s[2:].strip(), font_name=font_name, font_size=11)
        elif re.match(r"^\d+\.\s+", s):
            # Keep numbered list text clean
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35 if is_manuscript else 1.15
            add_formatted_runs(p, s, font_name=font_name, font_size=11)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.5 if is_manuscript else 1.2
            add_formatted_runs(p, s, font_name=font_name, font_size=11.5 if is_manuscript else 11)

    if is_manuscript:
        doc.add_page_break()
        h = doc.add_paragraph()
        add_formatted_runs(h, "**Tables**", font_name=font_name, font_size=13)

        t1 = pd.read_csv(os.path.join(RES_DIR, "Table1_Study_Cohorts.csv"))
        add_df_table(doc, t1, "Table 1. Overview of harmonized public datasets, independent experimental units, and analytical roles.", font_name=font_name, font_size=9.0)

        sp = pd.read_csv(os.path.join(RES_DIR, "rev_m1_spatial_block_rigor.csv"))
        sp_sub = sp[["stratum", "gene", "n_voxels", "n_blocks", "rho_voxel", "r_part_voxel", "p_perm_part_block"]].copy()
        sp_sub.columns = ["Stratum", "Gene", "Voxels", "600um Blocks", "Unadj. ρ", "Coord-adj. r", "Block-perm p"]
        add_df_table(doc, sp_sub, "Table 2. Spatial autocorrelation-adjusted CA3 Grik4-Cre projection vs. ISH coupling across CA1 strata (600-µm blocks).", font_name=font_name, font_size=8.5)

        ode = pd.read_csv(os.path.join(RES_DIR, "rev_m2_ode_stable_diagnostics.csv"))
        ode_sub = ode[["gene", "R2_unc", "R2_cpl", "delta_AIC", "loocv_R2_unc", "loocv_R2_cpl", "loocv_RMSE_cpl", "alpha"]].copy()
        ode_sub.columns = ["Gene", "R² (Unc.)", "R² (Cpl.)", "ΔAIC", "LOOCV R² (Unc.)", "LOOCV R² (Cpl.)", "LOOCV RMSE (Cpl.)", "α (CA3 input)"]
        add_df_table(doc, ode_sub, "Table 3. Exploratory ODE dynamical model comparison and leave-one-timepoint-out cross-validation (GSE283483).", font_name=font_name, font_size=8.8)

        doc.add_page_break()
        hf = doc.add_paragraph()
        add_formatted_runs(hf, "**Figures**", font_name=font_name, font_size=13)

        figs = [
            ("Figure 1. Allen Mouse Brain Connectivity and 3D ISH spatial architecture along the CA3–CA1 axis.",
             "Fig1_Allen_CA3_CA1_Spatial_Architecture.png"),
            ("Figure 2. Temporal dynamics and exploratory ODE modeling across 11 recovery time points (GSE283483).",
             "Fig2_Dynamic_CA3_CA1_ODE_Cascade.png"),
            ("Figure 3. Human paired CA1/CA3 validation and sex-dependent FOS–PGR co-expression (GSE29378).",
             "Fig3_Human_Paired_CA3_CA1_Sex_Differences.png"),
            ("Figure 4. Cross-scale regional and sex-bias synthesis heatmap across 16 orthologous genes.",
             "Fig4_CrossSpecies_Multimodal_Synthesis.png"),
        ]
        for cap, fname in figs:
            fpath = os.path.join(FIG_DIR, fname)
            if os.path.exists(fpath):
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(8)
                ip.paragraph_format.space_after = Pt(4)
                ip.add_run().add_picture(fpath, width=Inches(6.3))
                cp = doc.add_paragraph()
                cp.paragraph_format.space_after = Pt(12)
                add_formatted_runs(cp, f"**{cap}**", font_name=font_name, font_size=10)

    doc.save(docx_path)
    print("Saved Word file:", docx_path)

if __name__ == "__main__":
    md_to_docx(
        os.path.join(MS_DIR, "Manuscript_Draft.md"),
        os.path.join(MS_DIR, "Manuscript_CA3_CA1_Hippocampus.docx"),
        font_name="Times New Roman",
        is_manuscript=True,
    )
    md_to_docx(
        os.path.join(MS_DIR, "Cover_Letter_Brain_Research.md"),
        os.path.join(MS_DIR, "Cover_Letter_Brain_Research.docx"),
        font_name="Times New Roman",
        is_manuscript=False,
    )
    md_to_docx(
        os.path.join(MS_DIR, "Submission_Guide_0APC.md"),
        os.path.join(MS_DIR, "Submission_Guide_0APC.docx"),
        font_name="PingFang SC",
        is_manuscript=False,
    )
