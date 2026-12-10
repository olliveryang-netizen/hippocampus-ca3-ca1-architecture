import io
import json
import os
import zipfile
import requests

GRID_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data/allen_grids"

def fetch_annots():
    # 1. CCFv3 100um annotation_100.nrrd already downloaded if exists
    p100 = os.path.join(GRID_DIR, "annotation_100.nrrd")
    if not os.path.exists(p100):
        u100 = "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_100.nrrd"
        r = requests.get(u100, timeout=40)
        if r.status_code == 200:
            with open(p100, "wb") as f:
                f.write(r.content)

    # 2. Try direct classic atlas 200um gridAnnotation URL + WellKnownFile for 200um P56
    q = "https://api.brain-map.org/api/v2/data/WellKnownFile/query.json?criteria=[path$lk'*P56*gridAnnotation*']"
    rq = requests.get(q, timeout=25).json()
    msgs = rq.get("msg", [])
    if isinstance(msgs, list):
        for m in msgs[:5]:
            if isinstance(m, dict):
                print(" ", m.get("id"), m.get("path"), m.get("download_link"))

    # Also try direct classic atlas 200um gridAnnotation URL:
    # http://download.alleninstitute.org/informatics-archive/current-release/mouse_atlas/P56_Mouse_gridAnnotation.zip
    for u200 in [
        "https://download.alleninstitute.org/informatics-archive/current-release/mouse_atlas/P56_Mouse_gridAnnotation.zip",
        "https://api.brain-map.org/api/v2/well_known_file_download/197646835",
    ]:
        try:
            r2 = requests.get(u200, timeout=30)
            print("Try 200um:", u200, "status:", r2.status_code, "len:", len(r2.content))
            if r2.status_code == 200 and r2.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(r2.content)) as zf:
                    print("  Zip contents:", zf.namelist())
                    for name in zf.namelist():
                        if name.endswith(".raw") or name.endswith(".mhd"):
                            outn = "ish_gridAnnotation" + os.path.splitext(name)[1]
                            with open(os.path.join(GRID_DIR, outn), "wb") as f:
                                f.write(zf.read(name))
                break
        except Exception as e:
            print("  err:", e)

if __name__ == "__main__":
    fetch_annots()
