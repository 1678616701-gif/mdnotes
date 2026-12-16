#!/bin/bash
# Read-only monitoring; closing the viewer does not terminate the run.
cd "$(dirname "$0")"
echo 'Llama 2 13B   TP=4   real weights   7 Prefill + 7 Decode'
echo 'Ctrl+C stops this viewer only.'
tail -n 28 progress.log
last=''
while true; do
  stage=$(awk '/ START / {s=$3} END{print s}' progress.log)
  done_count=$(find run1 -name '*.done' | wc -l)
  latest=$(tail -n1 "run1/$stage.log" 2>/dev/null)
  if test -f "run1/$stage.done"; then latest='done; waiting for next GPU slot'; fi
  msg="[$done_count/14] $stage  $latest"
  if [[ "$msg" != "$last" ]]; then echo "$(date +%T) $msg"; last=$msg; fi
  if grep -q ' COMPLETE' progress.log; then echo 'COMPLETE'; break; fi
  if ! kill -0 "$1" 2>/dev/null; then tail -5 progress.log; break; fi
  sleep 1
done
