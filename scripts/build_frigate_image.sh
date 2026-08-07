#!/usr/bin/env bash
set -euo pipefail

FRIGATE_IMAGE="${FRIGATE_IMAGE:-ghcr.io/blakeblackshear/frigate:0.17.2}"
OUTPUT_IMAGE="${OUTPUT_IMAGE:-frigate-kinara:dev}"

docker build \
  --build-arg "FRIGATE_IMAGE=${FRIGATE_IMAGE}" \
  -t "${OUTPUT_IMAGE}" \
  -f docker/Dockerfile \
  .

echo "ZBUDOWANO: ${OUTPUT_IMAGE}"
echo "BAZA: ${FRIGATE_IMAGE}"
