import gzip
import io
import requests

def check_geo_series(gse):
    num = gse.replace("GSE", "")
    prefix = "GSE" + num[:-3] + "nnn" if len(num) > 3 else "GSEnnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    print(f"\n=== Checking {gse}: {url} ===")
    try:
        r = requests.get(url, timeout=25)
        if r.status_code != 200:
            print(f"  HTTP {r.status_code}")
            # check directory listing or soft
            return
        with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
            lines = []
            for _ in range(120):
                line = gz.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if s.startswith("!series_matrix_table_begin"):
                    # peek header + 3 rows
                    hdr = gz.readline().decode("utf-8", errors="replace").rstrip("\r\n")
                    row1 = gz.readline().decode("utf-8", errors="replace").rstrip("\r\n")
                    print(f"  Table cols={len(hdr.split(chr(9)))}, sample row1={row1[:120]}")
                    break
                if any(s.startswith(p) for p in ["!Series_title", "!Series_overall_design", "!Sample_title", "!Sample_characteristics_ch1", "!Sample_source_name_ch1"]):
                    lines.append(s[:350])
            for l in lines[:12]:
                print(" ", l)
    except Exception as e:
        print("  Error:", repr(e))

def check_allen_details():
    print("\n=== Checking Allen Donor Sex & CA3->CA1 Unionize ===")
    url = "https://api.brain-map.org/api/v2/data/query.json"
    # Check Connectivity donor fields and ProjectionStructureUnionize
    p = {
        "criteria": "model::SectionDataSet,rma::criteria,[failed$eqfalse],specimen(injections[primary_injection_structure_id$eq463]),rma::include,specimen(donor),rma::options[num_rows$eq10]"
    }
    r = requests.get(url, params=p, timeout=20).json()
    print("Primary CA3 injection rows:", len(r.get("msg", [])))
    if r.get("msg"):
        print("  Sample donor dict:", r["msg"][0].get("specimen", {}).get("donor"))

    # Check fallback connectivity rows (structure_id=463) + ProjectionStructureUnionize for CA1 (382) and CA3 (463)
    p2 = {
        "criteria": "model::SectionDataSet,rma::criteria,[id$eq179643824],rma::include,specimen(donor),projection_structure_unionizes[structure_id$in382,463,407,495]"
    }
    r2 = requests.get(url, params=p2, timeout=20).json()
    if r2.get("msg"):
        ds = r2["msg"][0]
        print("  Grik4-Cre CA3 ds 179643824 donor:", ds.get("specimen", {}).get("donor"))
        for u in ds.get("projection_structure_unionizes", []):
            print(f"    struct={u.get('structure_id')} hem={u.get('hemisphere_id')} is_inj={u.get('is_injection')} proj_dens={u.get('projection_density')} proj_int={u.get('projection_intensity')}")

    # Check ISH StructureUnionize for Fos (459, 80342219, 79912554)
    p3 = {
        "criteria": "model::StructureUnionize,rma::criteria,[section_data_set_id$in459,80342219,79912554],[structure_id$in382,463,407,495]"
    }
    r3 = requests.get(url, params=p3, timeout=20).json()
    print("  Fos ISH StructureUnionize rows:", len(r3.get("msg", [])))
    for u in r3.get("msg", [])[:12]:
        print(f"    ds={u.get('section_data_set_id')} struct={u.get('structure_id')} energy={u.get('expression_energy')} density={u.get('expression_density')}")

if __name__ == "__main__":
    for gse in ["GSE29378", "GSE283699", "GSE283483", "GSE151460", "GSE149074"]:
        check_geo_series(gse)
    check_allen_details()
