#!/usr/bin/env bash
# One part of the experiment in docs/image-quality.md.
# Usage: scripts/image_quality.sh timing|ROWS THREADS [OUTPUT_FOLDER]
# ROWS are rows of prompts/coco-val2014.tsv, such as 1-4.
set -euo pipefail

part=${1:?timing, or rows such as 1-4} threads=${2:?thread count} out=${3:-results/raw/image-quality}
configs=configs/image-quality prompts=prompts/coco-val2014.tsv
avl() { uv run --group backends --group quality avl "$@"; }
mkdir -p "$out"

if [[ $part == timing* ]]; then # timing-1, timing-2 and so on repeat this on several machines
  # The pairs that should take equal time. FP32 is left out: one image takes five minutes.
  avl run $configs/bf16-{06,09,12,19}.yaml $configs/mix-{08,12,16,25}.yaml --out "$out" \
    --set runtime.threads="$threads"
  exit
fi

images=$out/images-$part
gallery() { # CONFIG NAME NUDGE
  avl gallery "$1" --prompts $prompts --rows "$part" --out "$images/$2" --nudge "$3" \
    --set runtime.threads="$threads"
}
for config in $configs/*.yaml; do gallery "$config" "$(basename "$config" .yaml)" 0; done
# Control: the same program after a rounding-sized change to the starting noise.
gallery $configs/mix-25.yaml mix-25-nudged 1e-6
avl score "$images"/* --reference fp32-25 mix-25 --threads "$threads" --out "$out/scores-$part.jsonl"
uv run scripts/contact_sheet.py "$images" "$out/sheet-$part.jpg"
