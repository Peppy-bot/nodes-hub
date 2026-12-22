#!/usr/bin/env bash
# Build and push base Docker images with baked-in robot assets.
# Run whenever assets or base image versions change, then rebuild the SIF.
#
# The MuJoCo image is published as a multi-arch manifest (linux/amd64 +
# linux/arm64) so the node runs on both x86_64 and aarch64 hosts. Isaac Sim 6.2
# publishes an arm64 image too, but the Isaac node is validated on x86_64 only,
# so its image stays amd64. One of the MuJoCo image's dependencies,
# PyOpenGL-accelerate, is x86_64 only and is left out on arm64. It is an
# optional accelerator; see requirements.mujoco.txt.
#
# Set ISAAC_VERSION here or the mujoco pin in requirements.mujoco.txt.
# Commit the build inputs before publishing. Both images build from the
# committed sim_base_images tree and record its revision. This
# manifest is the single source of truth for the base image tags; the script
# rebuilds, pushes, and rewrites the sibling sim nodes' apptainer.def From:
# tags to match, so the tag is never edited by hand in two places.
#
# Requires GHCR package write access (docker login ghcr.io) and buildx.
# The Isaac publisher also needs Python 3.11+, regctl and zstd.
# The script provisions QEMU binfmt handlers and a docker-container buildx
# builder so the amd64 host can cross-build the arm64 layers.
#
# The Isaac image reads its bundles from the isaac-sim-assets bucket of R2
# and needs WALDO_R2_ACCESS_KEY_ID and WALDO_R2_SECRET_ACCESS_KEY. The MuJoCo
# image reads its models from the public waldo-assets store and needs no
# token.
#
# Usage:
#   bash sim_base_images/build_base_images.sh [--isaac-only|--mujoco-only]
set -euo pipefail

IMAGES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODES_DIR="$(cd "${IMAGES_DIR}/.." && pwd)"

# ── Version manifest ──────────────────────────────────────────────────────────
ISAAC_VERSION="6.2.0.1"  # mirrors nvcr.io/nvidia/isaac-sim upstream version
ISAAC_IMAGE_REV="25"     # bump when Isaac image content changes without an upstream version bump
MUJOCO_IMAGE_REV="25"    # bump when MuJoCo image content changes without an upstream version bump
IMAGE_NAMESPACE="ghcr.io/peppy-bot"
SOURCE_LABEL="org.opencontainers.image.source=https://github.com/Peppy-bot/nodes-hub"

# Target platforms. MuJoCo ships wheels for both arches; Isaac Sim is amd64 only.
MUJOCO_PLATFORMS="linux/amd64,linux/arm64"
ISAAC_PLATFORMS="linux/amd64"
BUILDX_BUILDER="peppy-multiarch"
# ─────────────────────────────────────────────────────────────────────────────

BUILD_ISAAC=1
BUILD_MUJOCO=1

case "${1:-}" in
    --isaac-only)
        BUILD_MUJOCO=0
        ;;
    --mujoco-only)
        BUILD_ISAAC=0
        ;;
    "")
        ;;
    *)
        echo "Usage: $0 [--isaac-only|--mujoco-only]" >&2
        exit 2
        ;;
esac

if (( BUILD_ISAAC )); then
    for tool in python3 regctl zstd; do
        if ! command -v "$tool" >/dev/null; then
            echo "ERROR: $tool is required to publish the Isaac image." >&2
            exit 1
        fi
    done
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        echo "ERROR: Python 3.11 or newer is required to publish Isaac." >&2
        exit 1
    fi
    export WALDO_R2_ACCESS_KEY_ID="${WALDO_R2_ACCESS_KEY_ID:?WALDO_R2_ACCESS_KEY_ID must be set to build the Isaac image}"
    export WALDO_R2_SECRET_ACCESS_KEY="${WALDO_R2_SECRET_ACCESS_KEY:?WALDO_R2_SECRET_ACCESS_KEY must be set to build the Isaac image}"
fi

REVISION="$(git -C "$NODES_DIR" rev-parse HEAD)"
changes="$(git -C "$NODES_DIR" status --porcelain --untracked-files=all -- sim_base_images)"
if [[ -n "$changes" ]]; then
    echo "ERROR: commit the sim_base_images inputs before publishing." >&2
    echo "$changes" >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
context="$work/context"
mkdir "$context"
git -C "$NODES_DIR" archive "$REVISION:sim_base_images" | tar -x -C "$context"

# The mujoco PyPI version that the MuJoCo image installs: the pin of
# requirements.mujoco.txt, read here so that the tag of the image cannot name
# another version than the image holds.
MUJOCO_VERSION="$(sed -nE 's/^mujoco==([^[:space:]]+)$/\1/p' "$context/requirements.mujoco.txt")"
if [[ ! "${MUJOCO_VERSION}" =~ ^[0-9]+(\.[0-9]+)+$ ]]; then
    echo "ERROR: requirements.mujoco.txt must pin one mujoco version as 'mujoco==<version>'" >&2
    echo "       (found '${MUJOCO_VERSION}')." >&2
    exit 1
fi

ISAAC_IMAGE="${IMAGE_NAMESPACE}/sim-isaac:${ISAAC_VERSION}-${ISAAC_IMAGE_REV}"
MUJOCO_IMAGE="${IMAGE_NAMESPACE}/sim-mujoco:${MUJOCO_VERSION}-${MUJOCO_IMAGE_REV}"

# ── buildx + cross-arch emulation setup ───────────────────────────────────────
# Multi-arch builds need a docker-container driver builder; the default "docker"
# driver can neither build multiple platforms nor push a manifest list. QEMU
# binfmt handlers let the host emulate arm64 while building the arm64 layers.
#
# Bootstrap images are pinned by digest (multi-arch OCI indexes) so the
# emulation and BuildKit versions are reproducible and tamper-evident. Refresh
# with `docker buildx imagetools inspect <ref>` when intentionally upgrading.
BINFMT_IMAGE="tonistiigi/binfmt@sha256:400a4873b838d1b89194d982c45e5fb3cda4593fbfd7e08a02e76b03b21166f0"
BUILDKIT_IMAGE="moby/buildkit@sha256:2f5adac4ecd194d9f8c10b7b5d7bceb5186853db1b26e5abd3a657af0b7e26ec"
# BuildKit denies host-network RUN steps unless its daemon starts with the
# network.host entitlement (a buildkitd flag, settable only at creation). The
# per-build --allow network.host requests it; this grants it.
BUILDKITD_FLAGS="--allow-insecure-entitlement network.host"

echo "==> Registering QEMU binfmt handlers (arm64 emulation)..."
docker run --privileged --rm "${BINFMT_IMAGE}" --install arm64

echo "==> Ensuring buildx builder '${BUILDX_BUILDER}' has the host-network entitlement..."
# Reuse the builder only if its buildkit daemon already carries the entitlement;
# otherwise replace it, since the flag cannot be added to a running builder. The
# underlying buildkit container's config is the reliable source of truth (a
# substring test on captured output avoids a grep -q/pipefail SIGPIPE race).
if docker buildx inspect "${BUILDX_BUILDER}" >/dev/null 2>&1 \
    && [[ "$(docker inspect "buildx_buildkit_${BUILDX_BUILDER}0" 2>/dev/null || true)" == *network.host* ]]; then
    echo "    reusing existing builder"
else
    docker buildx rm "${BUILDX_BUILDER}" >/dev/null 2>&1 || true
    # network=host puts the buildkit daemon on the host network; the buildkitd
    # flag additionally permits host-network RUN steps in the build.
    docker buildx create --name "${BUILDX_BUILDER}" \
        --driver docker-container \
        --driver-opt network=host \
        --driver-opt "image=${BUILDKIT_IMAGE}" \
        --buildkitd-flags "${BUILDKITD_FLAGS}" \
        --bootstrap
fi

# Fail fast if the active builder cannot actually build every target platform,
# rather than silently publishing a manifest that is missing an arch.
echo "==> Verifying builder '${BUILDX_BUILDER}' offers the target platforms..."
BUILDER_PLATFORMS="$(docker buildx inspect --bootstrap "${BUILDX_BUILDER}" || true)"
for platform in ${ISAAC_PLATFORMS//,/ } ${MUJOCO_PLATFORMS//,/ }; do
    if [[ "${BUILDER_PLATFORMS}" != *"${platform}"* ]]; then
        echo "ERROR: builder '${BUILDX_BUILDER}' does not report ${platform} support," >&2
        echo "       so emulation for it is unavailable. buildkit samples the binfmt" >&2
        echo "       handlers once at daemon start, so a builder that outlived the" >&2
        echo "       registration above reports stale platforms: 'docker buildx rm" >&2
        echo "       ${BUILDX_BUILDER}' and rerun. Aborting before publish." >&2
        exit 1
    fi
done
# ─────────────────────────────────────────────────────────────────────────────

if (( BUILD_ISAAC )); then
    layout="$work/layout"
    echo "==> Building + pushing Isaac base image (${ISAAC_IMAGE}) [${ISAAC_PLATFORMS}]..."
    docker buildx build \
        --builder "${BUILDX_BUILDER}" \
        --platform "${ISAAC_PLATFORMS}" \
        --allow network.host \
        --network=host \
        --secret id=rclone_key,env=WALDO_R2_ACCESS_KEY_ID \
        --secret id=rclone_secret,env=WALDO_R2_SECRET_ACCESS_KEY \
        --build-arg ISAAC_VERSION="${ISAAC_VERSION}" \
        -t "${ISAAC_IMAGE}" \
        -f "$context/Dockerfile.isaac" \
        --label "${SOURCE_LABEL}" \
        --label "org.opencontainers.image.revision=${REVISION}" \
        --provenance=false \
        --output "type=oci,tar=false,dest=$layout" \
        "$context"

    expected="$(python3 "$context/isaac_layers.py" "$layout")"
    regctl image copy "ocidir://$layout:${ISAAC_IMAGE##*:}" "$ISAAC_IMAGE"
    published="$(regctl image digest "$ISAAC_IMAGE")"
    if [[ "$published" != "$expected" ]]; then
        echo "ERROR: $ISAAC_IMAGE resolves to $published, expected $expected." >&2
        exit 1
    fi
    echo "Published $ISAAC_IMAGE@$published from $REVISION"
else
    echo "==> Skipping Isaac base image build."
fi

if (( BUILD_MUJOCO )); then
    echo "==> Building + pushing MuJoCo base image (${MUJOCO_IMAGE}) [${MUJOCO_PLATFORMS}]..."
    docker buildx build \
        --builder "${BUILDX_BUILDER}" \
        --platform "${MUJOCO_PLATFORMS}" \
        --allow network.host \
        --network=host \
        -t "${MUJOCO_IMAGE}" \
        -f "$context/Dockerfile.mujoco" \
        --label "${SOURCE_LABEL}" \
        --label "org.opencontainers.image.revision=${REVISION}" \
        --push \
        "$context"
else
    echo "==> Skipping MuJoCo base image build."
fi

# ── Sync sim node apptainer.def From: tags ────────────────────────────────────
# This manifest owns the base image tags; the sibling sim nodes track it here
# rather than being hand-edited. peppy's `node build` invokes a bare
# `apptainer build <sif> <def>` with no --build-arg support, so the tag cannot
# be templated at build time and is stamped into the def files instead.
sync_def_from() {
    local def_file="$1" image="$2" actual
    if [[ ! -f "${def_file}" ]]; then
        echo "ERROR: ${def_file} not found; cannot sync its From: tag." >&2
        exit 1
    fi
    sed -i -E "s|^(From:[[:space:]]+).*|\1${image}|" "${def_file}"
    # A def file that lost its From: line (or grew a second one) would leave the
    # sed a silent no-op and ship a stale tag against a freshly pushed image, so
    # read the line back rather than trusting sed's exit status.
    actual="$(sed -nE 's|^From:[[:space:]]+(.*)$|\1|p' "${def_file}")"
    if [[ "${actual}" != "${image}" ]]; then
        echo "ERROR: ${def_file} has no single 'From:' line to sync" >&2
        echo "       (wanted '${image}', found '${actual}')." >&2
        exit 1
    fi
    echo "    $(basename "$(dirname "${def_file}")")/apptainer.def -> ${image}"
}
echo "==> Syncing sim node apptainer.def From: tags..."
if (( BUILD_ISAAC )); then
    sync_def_from "${NODES_DIR}/sim_isaac/apptainer.def" "${ISAAC_IMAGE}"
fi
if (( BUILD_MUJOCO )); then
    sync_def_from "${NODES_DIR}/sim_mujoco/apptainer.def" "${MUJOCO_IMAGE}"
fi

echo "==> Done."
echo "    Pushed and synced:"
if (( BUILD_ISAAC )); then
    echo "      ${ISAAC_IMAGE}   (${ISAAC_PLATFORMS})"
fi
if (( BUILD_MUJOCO )); then
    echo "      ${MUJOCO_IMAGE}   (${MUJOCO_PLATFORMS})"
fi
echo "    Commit the updated apptainer.def files, then restage + rebuild each sim"
echo "    node. A bare 'peppy node build' reuses the snapshot staged by the last"
echo "    'peppy node add', which predates the From: restamp above:"
echo "      peppy node add \"${NODES_DIR}/sim_mujoco\" -sb --force"
echo "      peppy node add \"${NODES_DIR}/sim_isaac\" -sb --force"
