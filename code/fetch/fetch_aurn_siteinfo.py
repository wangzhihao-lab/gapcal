"""Fetch AURN site-info pages and 2023 hourly CSVs (2 s spacing).
Run: nohup .venv/bin/python -I fetch_aurn.py <ids.txt> <out_dir> > fetch.log 2>&1 &
"""
import csv, html, os, re, sys, time, urllib.request, urllib.error
from datetime import datetime

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
BASE = "https://uk-air.defra.gov.uk"

def get(url):
    for attempt in (1, 2):
        time.sleep(2)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            st = e.code
        except Exception as e:
            st = repr(e)
        print("FAIL", attempt, url, st, flush=True)
    return st, None

def text(b):
    t = b.decode("utf-8", "replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))

def d(s):
    try: return datetime.strptime(s, "%d/%m/%Y")
    except ValueError: return None

def main(ids_path, out):
    ids = open(ids_path).read().split()
    os.makedirs(out + "/sites/siteinfo_html", exist_ok=True)
    os.makedirs(out + "/site_data", exist_ok=True)
    rows = []
    for sid in ids:
        p = f"{out}/sites/siteinfo_html/{sid}.html"
        if os.path.exists(p):
            b = open(p, "rb").read(); st = 200
        else:
            st, b = get(f"{BASE}/networks/site-info?site_id={sid}")
            if b: open(p, "wb").write(b)
        if not b:
            rows.append(dict(site_id=sid, status=st)); continue
        t = text(b)
        g = lambda pat: (re.search(pat, t) or [None, ""])[1].strip()
        name = g(r"Site Information for (.*?)\(UKA")
        lat, lon = None, None
        m = re.search(r"Latitude/Longitude:\s*(-?[\d.]+),\s*(-?[\d.]+)", t)
        if m: lat, lon = m.group(1), m.group(2)
        pm = re.findall(r"(PM ?2\.5[^0-9]{0,80}?)\s(\d\d/\d\d/\d{4})\s(\d\d/\d\d/\d{4}|[A-Za-z]+)", t)
        pm_str = "; ".join(f"{a.strip()} {b_} {c}" for a, b_, c in pm)
        overlap = False
        for a, s, e in pm:
            ds, de = d(s), d(e)
            if ds and ds <= datetime(2023, 12, 31) and (de is None or de >= datetime(2023, 1, 1)):
                overlap = True
        rows.append(dict(
            site_id=sid, status=st, name=name, uka_id=g(r"UK-AIR ID:\s*(\S+)"), eu_id=g(r"EU Site ID:\s*(\S+)"),
            latitude=lat, longitude=lon, env_type=g(r"Site Location Environment Type:\s*(.*?) Site Address"),
            region=g(r"Government Region:\s*(.*?) Easting"), closed="closed" in t.lower() and "this monitoring site is closed" in t.lower(),
            in_aurn="Automatic Urban and Rural Monitoring Network (AURN)" in t or "Automatic Urban Monitoring Network" in t or "Automatic Rural Monitoring Network" in t,
            pm25_rows=pm_str, pm25_overlaps_2023=overlap))
        print("site", sid, st, name, flush=True)
    with open(out + "/sites/aurn_siteinfo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["site_id","status","name","uka_id","eu_id","latitude","longitude","env_type","region","closed","in_aurn","pm25_rows","pm25_overlaps_2023"])
        w.writeheader(); w.writerows(rows)
    todo = [r["site_id"] for r in rows if r.get("in_aurn") and r.get("pm25_overlaps_2023")]
    print("TODO", len(todo), flush=True)
    res = []
    for sid in todo:
        st, b = get(f"{BASE}/datastore/data_files/site_data/{sid}_2023.csv?v=1")
        if b: open(f"{out}/site_data/{sid}_2023.csv", "wb").write(b)
        res.append((sid, st, len(b) if b else 0))
        print("data", sid, st, len(b) if b else 0, flush=True)
    with open(out + "/sites/download_status.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["site_id","http_status","bytes"]); w.writerows(res)
    print("DONE", flush=True)

main(sys.argv[1], sys.argv[2])
