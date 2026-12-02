"""Fetch the 2023 hourly CSV of every listed AURN site (2 s between requests, generic UA, no e-mail).
Run: .venv/bin/python -I fetch_aurn_2023.py <ids.txt> <site_data dir> <status csv>
"""
import csv, sys, time, urllib.error, urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
URL = "https://uk-air.defra.gov.uk/datastore/data_files/site_data/{sid}_2023.csv?v=1"

def get(url):
    st = None
    for _ in (1, 2):
        time.sleep(2)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            st = e.code
            if e.code == 404:
                return st, None
        except Exception as e:  # network errors: retry once
            st = repr(e)
    return st, None

ids = Path(sys.argv[1]).read_text().split()
out, status = Path(sys.argv[2]), Path(sys.argv[3])
res = []
for sid in ids:
    p = out / f"{sid}_2023.csv"
    if p.exists():
        res.append((sid, "exists", p.stat().st_size)); continue
    st, b = get(URL.format(sid=sid))
    if b:
        p.write_bytes(b)
    res.append((sid, st, len(b) if b else 0))
    print(sid, st, len(b) if b else 0, flush=True)
with status.open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["site_id", "http_status", "bytes"]); w.writerows(res)
print("DONE", len(res), flush=True)
