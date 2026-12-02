"""Fetch the UK-AIR pre-formatted hourly site file of one year for every listed AURN site (E17 confirmation data).

Same source, URL pattern and request headers as code/fetch/fetch_aurn_2023.py (2 s pause before every request,
generic User-Agent, no e-mail, no token, one retry on a network error, 404 = no file of that year). Additions:
  * the year is a parameter;
  * a response that does not start with the UK-AIR notes line ("Data supplied by UK-AIR") is not saved and stops the
    run (a block, captcha or login page must not be retried around);
  * the run stops before a request once the files already saved total more than --max-mb (default 300) or --max-files
    (default 200), the agreed limits (2026-11-12);
  * one status row per site is appended to the status CSV (site_id, http_status, bytes, sha256, utc time), so the
    list can be fetched in several foreground calls; sites already in site_data are skipped and recorded as "exists".

Run (from the project root; downloads do not use the shared CPU ledger):
    .venv/bin/python -I code/fetch/fetch_aurn_year.py \
    --year 2024 --ids data/dl_aurn_e17/sites/candidates_2024.txt --out data/dl_aurn_e17/site_data \
    --status data/dl_aurn_e17/sites/download_status_2024.csv [--start 0 --stop 70]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import logging
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 "
      "Safari/537.36")
URL = "https://uk-air.defra.gov.uk/datastore/data_files/site_data/{sid}_{year}.csv?v=1"
HEAD = b"Data supplied by UK-AIR"
PAUSE_S = 2.0


class Blocked(RuntimeError):
    """The server returned something other than a UK-AIR site file."""


def get(url: str) -> tuple[int | str, bytes | None]:
    """GET with a pause before every attempt; one retry on a network error.

    Returns:
        (HTTP status or error text, body or None).
    """
    st: int | str = ""
    for _ in (1, 2):
        time.sleep(PAUSE_S)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            st = e.code
            if e.code == 404:
                return st, None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            st = repr(e)
    return st, None


def main() -> int:
    """Fetch the files; returns 0, or 2 when stopped by a block page or a size limit."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--status", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--max-mb", type=float, default=300.0)
    ap.add_argument("--max-files", type=int, default=200)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = args.ids.read_text().split()[args.start:args.stop]
    args.out.mkdir(parents=True, exist_ok=True)
    new = not args.status.exists()
    with args.status.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["site_id", "http_status", "bytes", "sha256", "utc"])
        for sid in ids:
            saved = list(args.out.glob(f"*_{args.year}.csv"))
            total = sum(p.stat().st_size for p in saved)
            if total > args.max_mb * 1e6 or len(saved) >= args.max_files:
                logger.error("limit reached before %s: %d files, %.1f MB", sid, len(saved), total / 1e6)
                return 2
            p = args.out / f"{sid}_{args.year}.csv"
            now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
            if p.exists():
                w.writerow([sid, "exists", p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(), now])
                continue
            st, body = get(URL.format(sid=sid, year=args.year))
            if body is not None and not body.startswith(HEAD):
                w.writerow([sid, f"{st} not a site file", len(body), hashlib.sha256(body).hexdigest(), now])
                fh.flush()
                logger.error("%s: response does not start with %r (first bytes %r); stopped", sid, HEAD, body[:80])
                return 2
            digest = ""
            if body:
                p.write_bytes(body)
                digest = hashlib.sha256(body).hexdigest()
            w.writerow([sid, st, len(body) if body else 0, digest, now])
            fh.flush()
            logger.info("%s %s %d", sid, st, len(body) if body else 0)
    logger.info("DONE %d ids", len(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
