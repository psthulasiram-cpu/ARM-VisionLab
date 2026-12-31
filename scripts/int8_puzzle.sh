#!/usr/bin/env bash
# One part of the experiment in docs/int8-puzzle.md.
# Usage: scripts/int8_puzzle.sh timing|sizes|images THREADS [OUTPUT_FOLDER]
set -euo pipefail

part=${1:?timing, sizes or images} threads=${2:?thread count} out=${3:-results/raw/int8-puzzle}
configs=configs/int8-puzzle
compiled=(executorch-{fp32,int8}-{guard,plain})
avl() { uv run --group backends avl "$@"; }
mkdir -p "$out"
avl hardware > "$out/hardware-$part.json"

profile() { # VERSION SIZE THREADS
  avl profile "$configs/$1.yaml" --set runtime.threads="$3" \
    workload.height="$2" workload.width="$2" > "$out/profile-$1-$2-t$3.json"
}

case $part in
  timing)
    avl ceilings --threads 1 "$threads" $((2 * threads)) > "$out/ceilings.json"
    avl run "$configs"/*.yaml --out "$out" --set runtime.threads="$threads"
    for version in "${compiled[@]}"; do
      for n in 1 "$threads" $((2 * threads)); do profile "$version" 512 "$n"; done
    done
    for version in pytorch-fp32 pytorch-bf16; do profile "$version" 512 "$threads"; done
    ;;
  sizes)
    for size in 256 384 512; do
      for version in "${compiled[@]}"; do profile "$version" "$size" "$threads"; done
    done
    ;;
  images)
    image() { # VERSION NAME NUDGE
      avl generate "$configs/$1.yaml" --out "$out/image-$2.png" --nudge "$3" \
        --set runtime.threads="$threads" workload.steps=25 workload.guidance_scale=7.5
    }
    for version in pytorch-{fp32,bf16} "${compiled[@]}"; do image "$version" "$version" 0; done
    # Control: the same two programs, with a rounding-sized change to the starting noise.
    for version in executorch-{fp32,int8}-plain; do image "$version" "$version-nudged" 1e-6; done
    ;;
  *) echo "unknown part: $part" >&2 && exit 2 ;;
esac
