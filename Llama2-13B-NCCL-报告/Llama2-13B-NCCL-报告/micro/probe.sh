#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p check
export LD_LIBRARY_PATH="$HOME/.conda/envs/vllm/lib/python3.12/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset NCCL_ALGO NCCL_PROTO
for attempt in {1..120}; do
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits > check/before.csv
  if awk -F, '$2<3072 || $3>80 {bad=1} END{exit bad || NR!=4}' check/before.csv; then
    cat check/before.csv
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,ENV timeout -k 5 75 ../single-20261203T060038Z.WYoWWB/build-cuda13.5/all_reduce_perf -g 4 -t 1 -d half -o sum -b 10240 -e 41943040 -f 2 -w 1 -n 2 -c 1 -U 1 > check/auto.log 2>&1
    tail -8 check/auto.log
    exit 0
  fi
  sleep 2
done
exit 3
