import gzip
import io
import json
import os
import requests
import pandas as pd

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
os.makedirs(DATA_DIR, exist_ok=True)

def fetch_gse283483_meta():
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE283nnn/GSE283483/matrix/GSE283483_series_matrix.txt.gz"
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    out_path = os.path.join(DATA_DIR, "GSE283483_series_matrix.txt.gz")
    with open(out_path, "wb") as f:
        f.write(r.content)
    titles, gsm_ids = [], []
    chars = []
    with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
        for line in gz:
            s = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                break
            if s.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in s.split("\t")[1:]]
            elif s.startswith("!Sample_geo_accession\t"):
                gsm_ids = [x.strip('"') for x in s.split("\t")[1:]]
            elif s.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip('"') for x in s.split("\t")[1:]])
    print("GSE283483 n_samples:", len(titles))
    prefixes = sorted(set(t.split("_")[0] for t in titles))
    print("GSE283483 sample prefixes:", prefixes)
    # Count by prefix
    pcounts = {}
    for t in titles:
        p = t.split("_")[0]
        pcounts[p] = pcounts.get(p, 0) + 1
    print("GSE283483 counts by prefix:", pcounts)

    # Also download counts file
    cnt_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE283nnn/GSE283483/suppl/GSE283483_241022_12tp_EE_raw_counts.txt.gz"
    rc = requests.get(cnt_url, timeout=60)
    rc.raise_for_status()
    cnt_path = os.path.join(DATA_DIR, "GSE283483_241022_12tp_EE_raw_counts.txt.gz")
    with open(cnt_path, "wb") as f:
        f.write(rc.content)
    df_head = pd.read_csv(cnt_path, sep="\t", nrows=5)
    print("GSE283483 counts shape preview cols:", len(df_head.columns), "first cols:", list(df_head.columns[:8]))

def fetch_gse29378():
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE29nnn/GSE29378/matrix/GSE29378_series_matrix.txt.gz"
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    out_path = os.path.join(DATA_DIR, "GSE29378_series_matrix.txt.gz")
    with open(out_path, "wb") as f:
        f.write(r.content)
    print("Saved GSE29378_series_matrix.txt.gz, size:", len(r.content))

    # Fetch GPL6947 annotation table
    gpl_url = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6947/annot/GPL6947.annot.gz"
    rg = requests.get(gpl_url, timeout=60)
    if rg.status_code == 200:
        gpl_path = os.path.join(DATA_DIR, "GPL6947.annot.gz")
        with open(gpl_path, "wb") as f:
            f.write(rg.content)
        print("Saved GPL6947.annot.gz, size:", len(rg.content))
    else:
        print("GPL6947 annot status:", rg.status_code)

def fetch_allen_connectivity_and_ish():
    url = "https://api.brain-map.org/api/v2/data/query.json"
    # Fetch all connectivity datasets with CA3 injection + their unionizes in CA1 (382, 407) and CA3 (463, 495)
    p = {
        "criteria": "model::SectionDataSet,rma::criteria,[failed$eqfalse],products[id$eq5],specimen(injections[structure_id$eq463]),rma::include,specimen(donor,injections(structure)),projection_structure_unionizes[structure_id$in382,463,407,495],rma::options[num_rows$eq200]"
    }
    r = requests.get(url, params=p, timeout=40)
    r.raise_for_status()
    data = r.json()
    conn_path = os.path.join(DATA_DIR, "allen_ca3_connectivity.json")
    with open(conn_path, "w") as f:
        json.dump(data, f)
    print("Saved allen_ca3_connectivity.json, rows:", len(data.get("msg", [])))

    # Curated panel of genes across IEGs, sex hormone receptors, CA3/CA1 markers, synaptic plasticity, GABA/Glu
    genes = [
        "Fos", "Fosb", "Fosl2", "Arc", "Egr1", "Egr2", "Npas4", "Jun", "Junb", "Nr4a1", "Homer1",
        "Esr1", "Esr2", "Gper1", "Ar", "Pgr", "Cyp19a1",
        "Grin1", "Grin2a", "Grin2b", "Gria1", "Gria2", "Grik4", "Camk2a", "Dlg4", "Syn1", "Bdnf", "Ntrk2",
        "Gad1", "Gad2", "Pvalb", "Sst", "Vip", "Oxtr", "Calb1", "Wfs1", "Bok", "Cacna1c", "Mapk1", "Creb1"
    ]
    ish_records = []
    for g in genes:
        pg = {
            "criteria": f"model::SectionDataSet,rma::criteria,[failed$eqfalse],products[id$eq1],genes[acronym$eq'{g}'],rma::include,specimen(donor),structure_unionizes[structure_id$in382,463,407,495,1089],rma::options[num_rows$eq10]"
        }
        rg = requests.get(url, params=pg, timeout=25).json()
        for row in rg.get("msg", []):
            row["_query_gene"] = g
            ish_records.append(row)
    ish_path = os.path.join(DATA_DIR, "allen_ish_panel.json")
    with open(ish_path, "w") as f:
        json.dump(ish_records, f)
    print("Saved allen_ish_panel.json, total section datasets:", len(ish_records))

if __name__ == "__main__":
    fetch_gse283483_meta()
    fetch_gse29378()
    fetch_allen_connectivity_and_ish()
