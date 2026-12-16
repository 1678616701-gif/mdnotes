#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 9>.lock
flock -n 9 || exit 2
export OUTPUT="$PWD/${1:-results}"
mkdir -p "$OUTPUT/kv"
export PATH="$HOME/.conda/envs/vllm/bin:$PATH"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
unset NCCL_ALGO NCCL_PROTO
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING
grep -q 'RING proto LL128' ../llama13b-tp4-1216/check/auto.log
nvidia-smi topo -m > "$OUTPUT/topo.txt"
for phase in Prefill Decode; do
  if [[ $phase == Prefill ]]; then
    order='Auto Ring-Simple Tree-Simple Ring-LL Tree-LL Ring-LL128 Tree-LL128'
  else
    order='Tree-LL128 Ring-LL128 Tree-LL Ring-LL Tree-Simple Ring-Simple Auto'
  fi
  for c in $order; do
    name=$phase-$c
    [[ -e "$OUTPUT/$name.done" ]] && continue
    unset NCCL_ALGO NCCL_PROTO
    if [[ $c != Auto ]]; then
      export NCCL_ALGO=${c%-*} NCCL_PROTO=${c#*-}
    fi
    for i in {1..150}; do
      snap=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
      sed "s/^/$(date -Is),$name,/" <<< "$snap" >> "$OUTPUT/load.csv"
      if awk -F, '$2+0<3072||$3+0>80 || $3~/N\/A/{bad=1} END{exit bad||NR!=4}' <<< "$snap"; then break; fi
      [[ $i != 150 ]] || exit 3
      sleep 2
    done
    export NCCL_DEBUG_FILE="$OUTPUT/$name-%p.trace"
    echo "$(date -Is) START $name"
    timeout -k 12 300 torchrun --standalone --nproc-per-node=4 model.py "$phase" "$c" > "$OUTPUT/$name.log" 2>&1 || { tail -80 "$OUTPUT/$name.log"; exit 4; }
    grep '^done' "$OUTPUT/$name.log"
    touch "$OUTPUT/$name.done"
  done
done
echo "$(date -Is) COMPLETE"
