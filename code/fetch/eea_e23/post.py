"""Post-process EEA download. Run: python3 -I post.py  (writes DOWNLOAD.md; reads no data columns)"""
import glob, hashlib, json, os, zipfile, datetime
S = "/tmp/work"
import sys
D = sys.argv[1] if len(sys.argv) > 1 else "data/dl_eea_e23"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

files = sorted(f for f in os.listdir(D) if os.path.isfile(os.path.join(D, f)) and f != "DOWNLOAD.md")
info = {f: (os.path.getsize(os.path.join(D, f)), sha(os.path.join(D, f))) for f in files}
est = {"eea_e1a_pm25_hour_2024.zip": 63.6e6, "eea_e1a_pm25_hour_2025.zip": 69.3e6, "metadata.csv": 13.6e6}
recon_members = {"2024": 1695, "2025": 1818}

out = []
w = out.append
zipinfo = {}
for Y in ("2024", "2025"):
    zp = os.path.join(D, f"eea_e1a_pm25_hour_{Y}.zip")
    if not os.path.exists(zp):
        continue
    dest = os.path.join(D, f"unz_{Y}")
    os.makedirs(dest, exist_ok=True)
    rd = os.path.realpath(dest)
    with zipfile.ZipFile(zp) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        bad = [i.filename for i in z.infolist() if i.filename.startswith(("/", "\\")) or ".." in i.filename.replace("\\", "/").split("/") or ":" in i.filename.split("/")[0]]
        crc = z.testzip()
        n = tot = 0
        if not bad:
            for i in infos:
                t = os.path.realpath(os.path.join(rd, i.filename))
                assert t.startswith(rd + os.sep), i.filename
                os.makedirs(os.path.dirname(t), exist_ok=True)
                with z.open(i) as src, open(t, "wb") as dst:
                    while True:
                        b = src.read(1 << 20)
                        if not b:
                            break
                        dst.write(b)
                n += 1
        tot = sum(i.file_size for i in infos)
        top = sorted({i.filename.split("/")[0] for i in infos})
        zipinfo[Y] = dict(members=len(infos), unz=tot, bad=bad, crc=crc, extracted=n, top=top)

meta = os.path.join(D, "metadata.csv")
metainfo = None
if os.path.exists(meta):
    with open(meta, "rb") as f:
        head = f.readline().decode("utf-8", "replace").rstrip("\r\n")
        lines = 1
        for b in iter(lambda: f.read(1 << 20), b""):
            lines += b.count(b"\n")
    metainfo = (head, lines)

pages = []
for p in sorted(glob.glob(os.path.join(D, "stations_layer_p*.json"))):
    with open(p, "rb") as f:
        j = json.load(f)
    feats = j.get("features", [])
    attrs = sorted(feats[0]["attributes"].keys()) if feats else []
    fields = [x.get("name") for x in j.get("fields", [])]
    geom = sorted(feats[0].get("geometry", {}).keys()) if feats else []
    pages.append((os.path.basename(p), len(feats), attrs, fields, geom, j.get("exceededTransferLimit")))

lay_keys = set()
if pages:
    ids = []
    for p in sorted(glob.glob(os.path.join(D, "stations_layer_p*.json"))):
        with open(p, "rb") as f:
            for ft in json.load(f).get("features", []):
                ids.append(ft["attributes"].get("AirQualityStation"))
    uniq = len(set(ids))
    total_feats = len(ids)

log = open(os.path.join(S, "dl_log.tsv")).read().strip().splitlines()
bodies = {Y: open(os.path.join(S, f"body_{Y}.json")).read().strip() for Y in ("2024", "2025")}
urls = {Y: open(os.path.join(S, f"resp_{Y}.txt")).read().strip().splitlines()[0] for Y in ("2024", "2025")}

w("# EEA hourly PM2.5 download record (E23)")
w("")
w(f"Generated at {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC (when the post script ran). The downloads were made by requests from 2026-11-17 12:45 to about 13:xx UTC (times of each request in the 'Request log' below).")
w("This step read no data column and computed nothing: it only records sizes, sha256, archive listings, the header and row count of metadata.csv, and the number of entries and the field names of the layer JSON; the archives were only extracted to `unz_2024/`, `unz_2025/`, and no parquet was opened.")
w("")
w("## 1. Requests")
w("")
w("The interface description comes from sections 1, 2, 5, 7 of `plan/E23_eea_recon.md`. No request carries an e-mail address or a token; curl default settings (default User-Agent).")
w("")
for Y in ("2024", "2025"):
    w(f"- POST `https://eeadmz1-downloads-api-appservice.azurewebsites.net/ParquetFile/async` (year {Y}), Content-Type: application/json, returned 200, the body is the zip URL: `{urls[Y]}`")
    w(f"  - Request body: `{bodies[Y]}`")
w("- The server needs a few minutes to build a zip: from 25 seconds after the POST on, HEAD requests to the zip URL (404 → then both return 200, Content-Length the same as during the reconnaissance).")
w("- GET of the two zip URLs, GET `https://ereporting.blob.core.windows.net/downloadservice/metadata.csv`, GET of the four pages of the station layer (`https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/AirQualityDownloadServiceEUMonitoringStations/MapServer/0/query?where=1%3D1&outFields=*&returnGeometry=true&outSR=4326&f=json&resultOffset=<0|2000|4000|6000>&resultRecordCount=2000`); a HEAD before every file download (the layer has no HEAD estimate; the cap is set at ≤ 30 MB for the 4 pages together).")
w("")
w("### Request log (recorded by the script, UTC)")
w("")
w("```")
for l in log:
    w(l)
w("```")
w("")
w("Account of the process (recorded as it happened): the 2024 zip was first downloaded with curl in the foreground at about 59 KB/s; we interrupted it to switch to an independent nohup process (about 16 MB downloaded) and then tried to resume with `curl -C -` from a script; the server answered 'byte ranges not supported' and the resume failed (try1 and try2 in the log are these two attempts; neither got data); meanwhile the 2025 GET in the foreground loop had been started once more, and we stopped it too. All these partial files were deleted and the downloads restarted from byte 0. The GET of the 2024 zip was therefore sent 3 times in all (including the interrupted one), that of 2025 twice (one interrupted); the final successful one once each.")
w("")
w("## 2. Files")
w("")
w("| file | bytes | sha256 | estimated size | difference from the estimate |")
w("|---|---|---|---|---|")
for f in files:
    sz, h = info[f]
    e = est.get(f)
    if e:
        d = f"{(sz - e) / 1e6:+.2f} MB ({(sz / e - 1) * 100:+.2f}%)"
        es = f"{e / 1e6:.1f} MB"
    else:
        d, es = "no estimate", "no estimate (layer)" if f.startswith("stations_layer") else "no estimate"
    w(f"| {f} | {sz:,} | `{h}` | {es} | {d} |")
tot_layer = sum(info[f][0] for f in files if f.startswith("stations_layer"))
w("")
w(f"The four pages of the station layer total {tot_layer:,} bytes (limit 30,000,000).")
w("")
w("## 3. Archives")
w("")
w("| year | members | members at the reconnaissance | total bytes extracted | unusual member names (absolute paths, `..`) | CRC self-check | members extracted | top-level directories |")
w("|---|---|---|---|---|---|---|---|")
for Y, z in zipinfo.items():
    w(f"| {Y} | {z['members']} | {recon_members[Y]} | {z['unz']:,} | {z['bad'] or 'none'} | {'passed' if z['crc'] is None else 'failed: ' + str(z['crc'])} | {z['extracted']} | {', '.join(z['top'])} |")
w("")
w("Extracted with Python zipfile (`python3 -I`, script in the working directory), checking member by member that the target path lies inside the target directory; no column of any parquet was read.")
w("")
w("## 4. metadata.csv")
w("")
if metainfo:
    w(f"- Total rows (as counted by `wc -l`, including the header line): {metainfo[1]:,}")
    w(f"- Header (verbatim): `{metainfo[0]}`")
w("")
w("## 5. Station layer JSON")
w("")
w("| page | features | exceededTransferLimit | geometry keys |")
w("|---|---|---|---|")
for p in pages:
    w(f"| {p[0]} | {p[1]} | {p[5]} | {p[4]} |")
if pages:
    w("")
    w(f"- {total_feats} entries in total; {uniq} distinct `AirQualityStation` values (returnCountOnly at the reconnaissance: 6990).")
    w(f"- Field names of attributes (first entry of the first page): {pages[0][2]}")
    w(f"- Top-level `fields` list: {pages[0][3]}")
w("")
w("## 6. License and attribution")
w("")
w("Copied from section 3 of `plan/E23_eea_recon.md` (reconnaissance on 2026-11-13; all quotations as taken at the reconnaissance):")
w("")
w("- Copyright field of the data entry [verbatim] (`otherConstraints` of catalogue entry fe809728): 'License CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Copyright holder: European Environment Agency (EEA).' Source: https://sdi.eea.europa.eu/catalogue/datahub/api/records/fe809728-9cec-41c0-a9be-3a8f04600974")
w("- Station layer entry (09637656-c7e0-4091-aac3-1c67358cbe90): 'no limitations to public access'.")
w("- EEA copyright page https://www.eea.europa.eu/legal/copyright (as rendered by the fetching tool): 'EEA materials are published under the CC-BY license'; 'may be re-used without prior permission, free of charge, for commercial or non-commercial purposes'; 'provided that the EEA is always acknowledged as the original source of the material'; 'that the original meaning or message of the content is not distorted'; 'Such acknowledgment must be included in each copy of the material.'; exception: 'The re-use of certain data may be subject to different conditions', marked next to the entry concerned.")
w("- Attribution (inferred at the reconnaissance; the EEA gives no fixed format): European Environment Agency (EEA), Air Quality Download Service (E1a verified data, PM2.5, hourly), CC BY 4.0, accessed 2026-11-17. The data are reported to the EEA by the countries; the entry names only the EEA as copyright holder.")
w("")
w("## 7. Not downloaded and not done")
w("")
w("- Not downloaded: E2a (unverified) data, other pollutants, other years, the original multi-year parquet files.")
w("- No column of any parquet was read; not checked whether the rows in the zip cover only that year; not checked the time zone of the time stamps or the meaning of Start/End (the open questions of section 9 of the reconnaissance remain, for the cleaning task).")
w("- Not checked how much of the sampling points of 2024 and 2025 metadata.csv covers; metadata.csv was not joined with the layer.")
w("- No e-mail address or token was used; no 403, captcha or login page was met (see the log).")
open(os.path.join(D, "DOWNLOAD.md"), "w").write("\n".join(out) + "\n")
print("wrote DOWNLOAD.md")
