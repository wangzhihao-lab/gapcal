#!/bin/bash
# Second round, started by the authors: metadata.csv again from byte 0, the station layer pages, then post.py.
# run: bash dl2.sh
S=/tmp/work
D=data/dl_eea_e23
LOG=$S/dl_log.tsv
cd "$D" || exit 1
log() { printf '%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"; }
log "NOTE second round (authors): metadata.csv try1 was cut by the server at 8404992 of 13574537 bytes (curl 18), try2 and try3 asked to resume and the server does not support byte ranges (curl 33, no data). The file is now fetched again from byte 0, at most twice."
URL=https://ereporting.blob.core.windows.net/downloadservice/metadata.csv
WANT=13574537
ok=0
for t in 4 5; do
  rm -f metadata.csv.part
  curl -sS -o metadata.csv.part -w '%{http_code} %{size_download}' "$URL" > "$S/last_code" 2>>"$S/dl.err"
  sz=$(stat -f %z metadata.csv.part 2>/dev/null || echo 0)
  log "GET $URL try$t (from byte 0) -> $(cat "$S/last_code") file=$sz"
  if [ "$sz" = "$WANT" ]; then mv -f metadata.csv.part metadata.csv; ok=1; break; fi
  sleep 45
done
if [ "$ok" != 1 ]; then
  rm -f metadata.csv.part
  log "STOP metadata.csv incomplete after the second round; the 8404992-byte partial file is left in place"
  echo "metadata_incomplete" > "$S/dl2_STATUS"
  exit 1
fi
BASE='https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/AirQualityDownloadServiceEUMonitoringStations/MapServer/0/query?where=1%3D1&outFields=*&returnGeometry=true&outSR=4326&f=json'
p=0
for off in 0 2000 4000 6000; do
  p=$((p+1))
  got=0
  for t in 1 2 3; do
    curl -sS -o "stations_layer_p$p.json" -w '%{http_code} %{size_download}' "$BASE&resultOffset=$off&resultRecordCount=2000" > "$S/last_code" 2>>"$S/dl.err"
    log "GET layer offset=$off try$t -> $(cat "$S/last_code")"
    case "$(cat "$S/last_code")" in 200*) got=1; break;; esac
    sleep 30
  done
  if [ "$got" != 1 ]; then log "STOP layer page $p not fetched"; echo "layer_failed" > "$S/dl2_STATUS"; exit 1; fi
  tot=$(cat stations_layer_p*.json | wc -c)
  if [ "$tot" -gt 30000000 ]; then log "STOP layer >30MB"; echo "layer_too_big" > "$S/dl2_STATUS"; exit 1; fi
  sleep 5
done
rm -f "$S/dl_STOP"
echo done > "$S/dl_DONE"
cd "$S" && python3 -I "$S/post.py" > "$S/post.out" 2>&1 && echo ok > "$S/post_STATUS" || echo failed > "$S/post_STATUS"
echo "post_$(cat "$S/post_STATUS")" > "$S/dl2_STATUS"
