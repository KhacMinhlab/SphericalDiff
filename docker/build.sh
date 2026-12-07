#!/usr/bin/env bash
# Build (and optionally push) the SphericalDiff container images.
#
# Usage:
#   ./docker/build.sh                        # build both images locally as :dev
#   ./docker/build.sh v1.0.0                 # build both as :v1.0.0
#   REGISTRY=ghcr.io/khacminhlab PUSH=1 ./docker/build.sh v1.0.0
#
# Run from the repository root (the build context must be the repo root).

set -euo pipefail

TAG="${1:-dev}"
REGISTRY="${REGISTRY:-}"
PUSH="${PUSH:-0}"

if [[ ! -f docker/Dockerfile || ! -f docker/requirements.txt ]]; then
    echo "ERROR: run this script from the repository root." >&2
    exit 1
fi

prefix=""
[[ -n "${REGISTRY}" ]] && prefix="${REGISTRY}/"

main_image="${prefix}sphericaldiff:${TAG}"
mgl_image="${prefix}sphericaldiff-mgltools:${TAG}"

echo "==> Building ${main_image}"
docker build -f docker/Dockerfile          -t "${main_image}" .

echo "==> Building ${mgl_image}"
docker build -f docker/Dockerfile.mgltools -t "${mgl_image}" .

echo "==> Image sizes"
docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' \
    | grep -E 'sphericaldiff(-mgltools)?' || true

if [[ "${PUSH}" == "1" ]]; then
    if [[ -z "${REGISTRY}" ]]; then
        echo "ERROR: set REGISTRY=... to push." >&2
        exit 1
    fi
    echo "==> Pushing"
    docker push "${main_image}"
    docker push "${mgl_image}"
    echo "==> Digests (cite these, not the tags)"
    docker inspect --format '{{index .RepoDigests 0}}' "${main_image}"
    docker inspect --format '{{index .RepoDigests 0}}' "${mgl_image}"
fi

echo "==> Done"
