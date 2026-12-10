import json
import requests

def check_apis():
    print("--- Testing NCBI GEO E-utilities ---")
    try:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        params = {
            "db": "gds",
            "term": '("CA1"[All Fields] AND "CA3"[All Fields]) AND ("male"[All Fields] AND "female"[All Fields]) AND hippocampus[All Fields]',
            "retmode": "json",
            "retmax": 20,
        }
        r = requests.get(url, params=params, timeout=15)
        print("NCBI status:", r.status_code)
        data = r.json()
        idlist = data.get("esearchresult", {}).get("idlist", [])
        print("Found GDS IDs:", len(idlist), idlist[:10])
        if idlist:
            sum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            sr = requests.get(sum_url, params={"db": "gds", "id": ",".join(idlist[:10]), "retmode": "json"}, timeout=15)
            sdata = sr.json().get("result", {})
            for gid in idlist[:10]:
                rec = sdata.get(gid, {})
                print(f"  {rec.get('accession')} | {rec.get('taxon')} | n={rec.get('n_samples')} | {rec.get('title')}")
    except Exception as e:
        print("NCBI error:", repr(e))

    print("\n--- Testing Allen Brain Map API ---")
    try:
        aurl = "https://api.brain-map.org/api/v2/data/query.json"
        aparams = {
            "criteria": "model::Structure,rma::criteria,[acronym$in'CA1','CA3','CA3sp','CA1sp']",
        }
        ar = requests.get(aurl, params=aparams, timeout=15)
        print("Allen status:", ar.status_code)
        adata = ar.json()
        for s in adata.get("msg", []):
            print(f"  Structure id={s.get('id')} acronym={s.get('acronym')} name={s.get('name')}")
    except Exception as e:
        print("Allen error:", repr(e))

if __name__ == "__main__":
    check_apis()
