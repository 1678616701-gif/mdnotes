#!/usr/bin/env bash
# Run a single TP=4 NCCL group at a time. No model weights are loaded.
set -euo pipefail
cd "$(dirname "$0")"
BIN="$HOME/a100-nccl/single-20261203T060038Z.WYoWWB/build-cuda13.5/all_reduce_perf"
export LD_LIBRARY_PATH="$HOME/.conda/envs/vllm/lib/python3.12/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset NCCL_ALGO NCCL_PROTO NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE
export NCCL_DEBUG=WARN
export LC_ALL=C
exec 9>.lock
flock -n 9 || { echo 'A run is active.'; exit 1; }
out=${1:-run-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -m700 "$out"
exec > >(tee "$out/progress.log") 2>&1
date -Is
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,driver_version,name --format=csv > "$out/devices.csv"
ldd "$BIN" > "$out/libs.txt"
sha256sum "$BIN" "$0" > "$out/sha256.txt"
cat "$HOME/a100-pd4-llama2-13b/ringtree-1215-01/model/config.json" > "$out/model.json"
python3 - "$out/model.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
assert (m['hidden_size'],m['num_hidden_layers'],m['torch_dtype'],m['max_position_embeddings'])==(5120,40,'float16',4096)
PY
echo "time,group,phase,index,free_MiB,util_pct,power_W" > "$out/load.csv"
sample(){
  data=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu,power.draw --format=csv,noheader,nounits)
  echo "$data" | sed "s/^/$(date -Is),$tag,$1,/" >> "$out/load.csv"
}
# Give other jobs headroom; never preempt another user's process.
wait_slot(){
  for i in {1..150}; do
    sample before
    if awk -F, '$2+0<3072 || $3+0>80 || $3~/N\/A/ {bad=1} END{exit bad || NR!=4}' <<< "$data"; then return 0; fi
    if ((i%15==1)); then echo "Waiting for GPU headroom: $tag"; fi
    sleep 2
  done
  echo "No slot for $tag"; exit 3
}
# Confirm both LL128 columns have positive model bandwidth on this topology.
python3 - <<'PY'
import re
s=open("check/auto.log").read()
assert "Out of bounds values : 0 OK" in s and "nccl-library=23007" in s
line=next(x for x in s.splitlines() if re.search(r'INFO +AllReduce +[|]',x))
bw=re.findall(r'/\s*([0-9.]+)',line)
assert len(bw)>=6 and all(float(bw[i])>0 for i in (1,4)), "LL128 unavailable"
PY
args=(-g 4 -t 1 -d half -o sum -b 10240 -e 41943040 -f 2 -w 20 -n 100 -c 1 -U 1)
echo "all_reduce_perf ${args[*]}"
for r in 1 2 3; do
  case "$r" in
  1) order="Ring-Simple Tree-Simple Ring-LL Tree-LL Ring-LL128 Tree-LL128 Auto";;
  2) order="Auto Tree-LL128 Ring-LL128 Tree-LL Ring-LL Tree-Simple Ring-Simple";;
  3) order="Tree-LL Ring-LL Tree-LL128 Auto Ring-LL128 Ring-Simple Tree-Simple";;
  esac
  for config in $order; do
    tag="r$r-$config"
    log="$out/$tag.log"
    wait_slot
    unset NCCL_ALGO NCCL_PROTO
    if [[ $config != Auto ]]; then
      export NCCL_ALGO=${config%-*}
      export NCCL_PROTO=${config#*-}
    fi
    echo "$(date +%T) $tag  NCCL_ALGO=${NCCL_ALGO:-unset} NCCL_PROTO=${NCCL_PROTO:-unset}"
    timeout -k 5 120 "$BIN" "${args[@]}" > "$log" 2>&1 || { tail "$log"; exit 4; }
    sample after
    grep -q 'Out of bounds values : 0 OK' "$log" || { tail "$log"; exit 5; }
    awk '$3=="half"&&$4=="sum"{n++;if($1!=10240*2^(n-1)||$9!=0||$13!=0) bad=1}END{exit n!=13||bad}' "$log" || { tail "$log"; exit 6; }
    awk '$1==10240 || $1==41943040 {print "  bytes=" $1, "in-place us=" $10, "busbw=" $12, "GB/s"}' "$log"
    sleep 1
  done
done
date -Is
echo "Done: 21 scans, 273 rows (in-place + out-of-place)."
touch "$out/complete"

