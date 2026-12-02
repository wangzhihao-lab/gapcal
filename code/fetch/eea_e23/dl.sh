#!/bin/bash
# run: nohup bash dl.sh > dl.out 2>&1 &
S=/tmp/work
D=data/dl_eea_e23
LOG=$S/dl_log.tsv
cd "$D" || exit 1
log() { printf '%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> $LOG; }
# fetch URL OUTFILE LIMIT_BYTES RESUME(0/1)
fetch() {
  url="$1"; out="$2"; lim="$3"; res="$4"
  hh=$(curl -sSI "$url"); code=$(echo "$hh" | head -1 | awk '{print $2}')
  len=$(echo "$hh" | tr -d '\r' | awk -F': ' 'tolower($1)=="content-length"{print $2}')
  log "HEAD $url -> $code len=$len"
  if [ "$code" != "200" ] || [ -z "$len" ] || [ "$len" -gt "$lim" ]; then log "STOP $out head check failed"; echo "STOP $out" >> $S/dl_STOP; return 1; fi
  for t in 1 2 3; do
    if [ "$res" = 1 ]; then curl -sS -C - -o "$out" -w '%{http_code} %{size_download}' "$url" > $S/last_code 2>>$S/dl.err; else curl -sS -o "$out" -w '%{http_code} %{size_download}' "$url" > $S/last_code 2>>$S/dl.err; fi
    log "GET $url try$t -> $(cat $S/last_code) file=$(stat -f %z "$out")"
    if [ "$(stat -f %z "$out")" = "$len" ]; then return 0; fi
    sleep 30; res=1
  done
  echo "FAIL $out" >> $S/dl_STOP; return 1
}
for Y in 2024 2025; do
  U=$(head -1 $S/resp_$Y.txt)
  fetch "$U" eea_e1a_pm25_hour_$Y.zip 130000000 0 || exit 1
done
fetch https://ereporting.blob.core.windows.net/downloadservice/metadata.csv metadata.csv 27200000 0 || exit 1
# layer pages: no HEAD estimate; cumulative cap 30 MB
BASE='https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/AirQualityDownloadServiceEUMonitoringStations/MapServer/0/query?where=1%3D1&outFields=*&returnGeometry=true&outSR=4326&f=json'
p=0
for off in 0 2000 4000 6000; do
  p=$((p+1))
  for t in 1 2 3; do
    curl -sS -o stations_layer_p$p.json -w '%{http_code} %{size_download}' "$BASE&resultOffset=$off&resultRecordCount=2000" > $S/last_code 2>>$S/dl.err
    log "GET layer offset=$off try$t -> $(cat $S/last_code)"
    case "$(cat $S/last_code)" in 200*) break;; esac
    sleep 30
  done
  tot=$(cat stations_layer_p*.json | wc -c)
  if [ "$tot" -gt 30000000 ]; then echo "STOP layer >30MB" >> $S/dl_STOP; exit 1; fi
  sleep 5
done
echo done > $S/dl_DONE
