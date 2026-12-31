#!/usr/bin/env bash
# One part of the experiment in docs/fp16-attention.md.
# Usage: scripts/fp16_attention.sh timing|kernels|sizes|prompt-1..prompt-4 THREADS [OUTPUT_FOLDER]
set -euo pipefail

part=${1:?timing, kernels, sizes or prompt-N} threads=${2:?thread count} out=${3:-results/raw/fp16-attention}
old=configs/int8-puzzle new=configs/fp16-attention
int8_fp32=$old/executorch-int8-plain.yaml
int8_fp16=$new/executorch-int8-fp16-attention.yaml
mix=$new/executorch-int8-fp16-attention-bf16-rest.yaml
prompts=(
  "a small kitchen with a low ceiling"
  "a photograph of a red bicycle leaning against a brick wall"
  "a bowl of fresh fruit on a wooden table"
  "a snowy mountain lake at sunrise"
)
avl() { uv run --group backends avl "$@"; }
mkdir -p "$out"
avl hardware > "$out/hardware-$part.json"

profile() { # CONFIG SIZE THREADS
  avl profile "$1" --set runtime.threads="$3" workload.height="$2" workload.width="$2" \
    > "$out/profile-$(basename "$1" .yaml)-$2-t$3.json"
}

case $part in
  timing* | kernels*) # timing-1, timing-2 and so on repeat the same work on several machines
    avl ceilings --threads 1 "$threads" $((2 * threads)) > "$out/ceilings.json"
    if [[ $part == timing* ]]; then # "kernels" leaves out the repeated timings
      avl run $old/*.yaml "$int8_fp16" "$mix" --out "$out" --set runtime.threads="$threads"
    fi
    for config in $old/*.yaml "$int8_fp16"; do profile "$config" 512 "$threads"; done
    ;;
  sizes)
    for size in 256 384 512 768; do
      for config in "$int8_fp32" "$int8_fp16"; do profile "$config" "$size" "$threads"; done
    done
    ;;
  prompt-[1-4])
    settings=(runtime.threads="$threads" workload.steps=25 workload.guidance_scale=7.5
      workload.prompt="${prompts[${part#prompt-}-1]}")
    image() { # CONFIG NAME NUDGE
      avl generate "$1" --out "$out/$part-$2.png" --nudge "$3" --set "${settings[@]}"
    }
    image $old/pytorch-fp32.yaml pytorch-fp32 0
    image $old/pytorch-bf16.yaml pytorch-bf16 0
    image $new/executorch-fp32-fp16-attention.yaml executorch-fp32-fp16-attention 0
    image "$int8_fp32" executorch-int8-plain 0
    image "$int8_fp32" executorch-int8-plain-nudged 1e-6
    image "$int8_fp16" executorch-int8-fp16-attention 0
    image "$mix" executorch-int8-fp16-attention-bf16-rest 0
    avl error $old/pytorch-fp32.yaml $old/pytorch-bf16.yaml $old/executorch-fp32-plain.yaml \
      $new/executorch-fp32-fp16-attention.yaml "$int8_fp32" "$int8_fp16" \
      --every 6 --set "${settings[@]}" > "$out/$part-error.json"
    ;;
  *) echo "unknown part: $part" >&2 && exit 2 ;;
esac
