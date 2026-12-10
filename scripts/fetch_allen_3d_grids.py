import io
import json
import os
import zipfile
import requests
import numpy as np

DATA_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data"
GRID_DIR = os.path.join(DATA_DIR, "allen_grids")
os.makedirs(GRID_DIR, exist_ok=True)

def download_ish_grid(ds_id, label):
    out_raw = os.path.join(GRID_DIR, f"ish_{label}_{ds_id}_energy.raw")
    out_mhd = os.path.join(GRID_DIR, f"ish_{label}_{ds_id}_energy.mhd")
    if os.path.exists(out_raw) and os.path.exists(out_mhd):
        return True
    url = f"https://api.brain-map.org/grid_data/download/{ds_id}?include=energy"
    r = requests.get(url, timeout=40)
    if r.status_code != 200:
        print(f"  ISH {label} ({ds_id}) failed: HTTP {r.status_code}")
        return False
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in zf.namelist():
            if name.endswith(".raw"):
                with open(out_raw, "wb") as f:
                    f.write(zf.read(name))
            elif name.endswith(".mhd"):
                with open(out_mhd, "wb") as f:
                    f.write(zf.read(name))
    print(f"  Downloaded ISH grid {label} ({ds_id})")
    return True

def download_conn_grid(ds_id, label):
    out_raw = os.path.join(GRID_DIR, f"conn_{label}_{ds_id}_density.raw")
    out_mhd = os.path.join(GRID_DIR, f"conn_{label}_{ds_id}_density.mhd")
    if os.path.exists(out_raw) and os.path.exists(out_mhd):
        return True
    url = f"https://api.brain-map.org/grid_data/download/{ds_id}?include=density"
    r = requests.get(url, timeout=40)
    if r.status_code != 200:
        print(f"  Conn {label} ({ds_id}) failed: HTTP {r.status_code}")
        return False
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in zf.namelist():
            if name.endswith(".raw"):
                with open(out_raw, "wb") as f:
                    f.write(zf.read(name))
            elif name.endswith(".mhd"):
                with open(out_mhd, "wb") as f:
                    f.write(zf.read(name))
    print(f"  Downloaded Conn grid {label} ({ds_id})")
    return True

def download_ccf_annotation_200():
    # Allen 200um annotation volume (matches 67 x 41 x 58 grid)
    out_path = os.path.join(GRID_DIR, "annotation_200.nrrd")
    if os.path.exists(out_path):
        return True
    urls = [
        "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_200.nrrd",
        "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2015/annotation_200.nrrd",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=40)
            if r.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                print(f"  Downloaded CCF 200um annotation from {u} ({len(r.content)} bytes)")
                return True
        except Exception as e:
            print("  Annot url error:", u, e)
    # Fallback: atlas_id=1 200um gridAnnotation
    fb = "https://api.brain-map.org/grid_data/download/1?include=annotation"
    r = requests.get(fb, timeout=40)
    print("  Fallback annotation status:", r.status_code)
    return False

if __name__ == "__main__":
    print("Downloading CCF 200um annotation...")
    download_ccf_annotation_200()

    with open(os.path.join(DATA_DIR, "allen_ish_panel.json")) as f:
        ish_list = json.load(f)
    # Prefer coronal (plane_id=1) if available, else sagittal, pick all for Fos and 1-2 per key gene
    target_genes = ["Fos", "Fosb", "Arc", "Egr1", "Nr4a1", "Homer1", "Npas4", "Ar", "Esr1", "Esr2", "Pgr", "Oxtr", "Bdnf", "Grin2b", "Grik4", "Wfs1", "Bok", "Cacna1c", "Camk2a", "Dlg4"]
    seen = {}
    for row in ish_list:
        g = row["_query_gene"]
        if g not in target_genes:
            continue
        # prefer coronal (plane_of_section_id == 1)
        if g not in seen or row.get("plane_of_section_id") == 1:
            seen[g] = row["id"]
    # Also ensure all 3 Fos datasets
    fos_ids = [r["id"] for r in ish_list if r["_query_gene"] == "Fos"]
    print("Downloading ISH 3D grids for", len(seen), "genes + all Fos replicates...")
    for g, ds_id in seen.items():
        download_ish_grid(ds_id, g)
    for fid in fos_ids:
        download_ish_grid(fid, "Fos")

    # Download Grik4-Cre CA3 connectivity grids (2 Female, 2 Male) + 2 WT Male
    conn_targets = [
        (177606858, "F_Grik4"),
        (177780284, "F_Grik4"),
        (179643824, "M_Grik4"),
        (178382220, "M_Grik4"),
        (113935285, "M_WT"),
        (114429338, "M_WT"),
    ]
    print("Downloading Connectivity 3D grids...")
    for cid, lbl in conn_targets:
        download_conn_grid(cid, lbl)
