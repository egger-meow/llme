#!/bin/sh
set -eu
py=../llm/envs/twin500/bin/python
manifest=docs/twin500/2026-12-07-finetune/split_manifest.json
runs=ref/twin500_sd/runs
export OPENAI_API_KEY=''
until curl -fsS --max-time 2 http://127.0.0.1:8768/health >/dev/null 2>&1; do sleep 5; done
for suffix in -answer-only ''; do
 model=qwen3.5-9b-twin500-ft64$suffix
 orig=qwen35-9b-ft64$suffix-t0-nothink
 repaired=$orig-cap24576
 if [ ! -d "$runs/$repaired" ]; then cp -R "$runs/$orig" "$runs/$repaired"; fi
 "$py" -m twin500_sd run --run "$repaired" --model "$model" --pids-file "$manifest" --study targeting_fairness --concurrency 3 --temperature 0 --seed 42 --max-tokens 24576 --retry-failed
 "$py" -m twin500_sd score --run "$repaired" --pids-file "$manifest" --completed-only
done
for seed in 42 43 44; do
 for suffix in '' -answer-only; do
  run=qwen35-9b-ft64$suffix-t07-s$seed
  for study in hiring_algorithms preference_redistribution privacy targeting_fairness; do
   cap=16384
   if [ "$study" = targeting_fairness ]; then cap=24576; fi
   "$py" -m twin500_sd run --run "$run" --model "qwen3.5-9b-twin500-ft64$suffix" --pids-file "$manifest" --study "$study" --concurrency 3 --temperature 0.7 --seed "$seed" --max-tokens "$cap"
  done
  "$py" -m twin500_sd score --run "$run" --pids-file "$manifest" --completed-only
 done
done
