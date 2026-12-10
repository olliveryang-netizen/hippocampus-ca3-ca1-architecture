import gzip
import io
import json
import requests

def check_allen_connectivity_sex():
    print("=== 1. Allen Connectivity: All CA3 primary/secondary injections by sex ===")
    url = "https://api.brain-map.org/api/v2/data/query.json"
    # Query all connectivity datasets (product id=5) with injection in CA3 (463)
    p = {
        "criteria": "model::SectionDataSet,rma::criteria,[failed$eqfalse],products[id$eq5],specimen(injections[structure_id$eq463]),rma::include,specimen(donor,injections(structure)),rma::options[num_rows$eq200]"
    }
    r = requests.get(url, params=p, timeout=25).json()
    rows = r.get("msg", [])
    print(f"Total connectivity datasets with CA3 injection: {len(rows)}")
    sex_counts = {}
    primary_ca3 = []
    for ds in rows:
        spec = ds.get("specimen") or {}
        donor = spec.get("donor") or {}
        sex = donor.get("sex")
        sex_counts[sex] = sex_counts.get(sex, 0) + 1
        injs = spec.get("injections") or []
        prim_ids = [inj.get("primary_injection_structure_id") for inj in injs]
        if 463 in prim_ids or any((inj.get("structure") or {}).get("acronym") == "CA3" for inj in injs):
            primary_ca3.append((ds.get("id"), sex, donor.get("strain"), donor.get("name"), prim_ids))
    print("Sex counts (all CA3-related):", sex_counts)
    prim_sex = {}
    for _, s, _, _, _ in primary_ca3:
        prim_sex[s] = prim_sex.get(s, 0) + 1
    print("Primary CA3 sex counts:", prim_sex, "total primary:", len(primary_ca3))
    for item in primary_ca3[:15]:
        print(" ", item)

def check_gse_details(gse):
    num = gse.replace("GSE", "")
    prefix = "GSE" + num[:-3] + "nnn" if len(num) > 3 else "GSEnnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    r = requests.get(url, timeout=30)
    print(f"\n=== {gse} Sample Breakdown ===")
    titles, chars, supps = [], [], []
    platform = ""
    with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
        for line in gz:
            s = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                break
            if s.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in s.split("\t")[1:]]
            elif s.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip('"') for x in s.split("\t")[1:]])
            elif s.startswith("!Sample_platform_id\t"):
                platform = s.split("\t")[1].strip('"')
            elif s.startswith("!Series_supplementary_file\t"):
                supps.append(s.split("\t")[1].strip('"'))
    print(f"n_samples={len(titles)}, platform={platform}")
    print("supps:", supps[:5])
    for i in range(min(5, len(titles))):
        c_str = " | ".join(c[i] for c in chars if i < len(c))
        print(f"  Sample {i}: {titles[i]} || {c_str}")
    # Summarize unique values per characteristic row
    for idx, crow in enumerate(chars):
        vals = {}
        for v in crow:
            vals[v] = vals.get(v, 0) + 1
        if len(vals) <= 15:
            print(f"  Char[{idx}]: {vals}")
        else:
            print(f"  Char[{idx}]: {len(vals)} unique (sample: {list(vals.keys())[:5]})")

if __name__ == "__main__":
    check_allen_connectivity_sex()
    for gse in ["GSE29378", "GSE283483", "GSE283699"]:
        check_gse_details(gse)
