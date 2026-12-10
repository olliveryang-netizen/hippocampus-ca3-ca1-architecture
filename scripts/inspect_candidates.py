import json
import requests

def inspect_geo():
    print("=== 1. Broad GEO Search for CA1 + CA3 + sex/Fos ===")
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    queries = [
        '("CA1"[All Fields] AND "CA3"[All Fields]) AND ("male"[All Fields] AND "female"[All Fields]) AND hippocampus[All Fields]',
        '("CA1"[All Fields] AND "CA3"[All Fields]) AND ("Fos"[All Fields] OR "c-Fos"[All Fields]) AND hippocampus[All Fields]',
        'GSE29378[Accession] OR GSE283483[Accession] OR GSE283699[Accession] OR GSE292803[Accession]',
    ]
    all_ids = []
    for q in queries:
        r = requests.get(url, params={"db": "gds", "term": q, "retmode": "json", "retmax": 25}, timeout=20)
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        print(f"Query: {q[:70]}... -> {len(ids)} IDs")
        for i in ids:
            if i not in all_ids:
                all_ids.append(i)

    if all_ids:
        sum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        sr = requests.get(sum_url, params={"db": "gds", "id": ",".join(all_ids[:40]), "retmode": "json"}, timeout=20)
        sdata = sr.json().get("result", {})
        for gid in all_ids[:40]:
            rec = sdata.get(gid, {})
            acc = rec.get("accession", "")
            if not acc.startswith("GSE"):
                continue
            print(f"  {acc} | {rec.get('taxon')} | n={rec.get('n_samples')} | {rec.get('gdsType')} | {rec.get('title')}")
            supp = rec.get("suppfile", "")
            if supp:
                print(f"     suppfile: {supp}")

def inspect_allen():
    print("\n=== 2. Allen Connectivity Atlas: CA3 (463) Injections ===")
    url = "https://api.brain-map.org/api/v2/data/query.json"
    # Connectivity SectionDataSet with primary injection structure 463 (CA3)
    params = {
        "criteria": "model::SectionDataSet,rma::criteria,[failed$eqfalse],products[id$eq5],treatments[id$eq100],specimen(injections[primary_injection_structure_id$eq463]),rma::include,specimen(donor(sex)),rma::options[num_rows$eq50]"
    }
    r = requests.get(url, params=params, timeout=20)
    data = r.json()
    print("Connectivity success:", data.get("success"), "rows:", len(data.get("msg", [])))
    # Try simpler query if needed
    if not data.get("msg"):
        params2 = {
            "criteria": "model::SectionDataSet,rma::criteria,[failed$eqfalse],specimen(injections[structure_id$eq463]),rma::include,specimen(donor),rma::options[num_rows$eq50]"
        }
        r2 = requests.get(url, params=params2, timeout=20)
        data2 = r2.json()
        print("Connectivity fallback rows:", len(data2.get("msg", [])))
        for row in data2.get("msg", [])[:15]:
            donor = (row.get("specimen") or {}).get("donor") or {}
            print(f"  ds_id={row.get('id')} | donor_sex={donor.get('sex_id')} | donor={donor.get('name')} | age_id={donor.get('age_id')}")

    print("\n=== 3. Allen ISH Atlas: Fos & Hormone Receptors ===")
    genes = ["Fos", "Arc", "Egr1", "Esr1", "Esr2", "Ar", "Grin2b", "Bdnf"]
    for g in genes:
        p = {
            "criteria": f"model::SectionDataSet,rma::criteria,[failed$eqfalse],products[id$eq1],genes[acronym$eq'{g}'],rma::include,specimen(donor),rma::options[num_rows$eq20]"
        }
        rg = requests.get(url, params=p, timeout=20).json()
        rows = rg.get("msg", [])
        print(f"  Gene {g}: {len(rows)} ISH datasets -> ids={[x.get('id') for x in rows[:5]]}")

if __name__ == "__main__":
    inspect_geo()
    inspect_allen()
