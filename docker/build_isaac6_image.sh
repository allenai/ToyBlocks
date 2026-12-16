#!/bin/bash
# Build the Isaac 6 image (docker/isaac6.dockerfile) from a fresh blobless clone of ToyBlocks at
# REF, with the curobo, IsaacLab, maniflow-tb and molmo2 submodules at the commits REF pins
# (pyproject.toml installs Isaac Lab, maniflow-tb and molmo2 from them).
#
#   docker/build_isaac6_image.sh <ref> <work-dir>
#   e.g. docker/build_isaac6_image.sh main /tmp/isaac6_img
#
# The ref must be pushed: the clone comes from GitHub (TOYBLOCKS_REPO overrides the URL). Tags the
# image toyblocks-isaac6:<sha>.
set -euo pipefail
REF=${1:?ref (branch or commit)}
WORK=${2:?work dir for the build context}
HERE=$(cd "$(dirname "$0")" && pwd)

rm -rf "$WORK/toyblocks"
mkdir -p "$WORK"
REPO=${TOYBLOCKS_REPO:-https://github.com/allenai/toyblocks}
git clone -q --filter=blob:none --no-checkout "$REPO" "$WORK/toyblocks"
cd "$WORK/toyblocks"
git checkout -q "$REF"
# For a `git fetch` inside the image: point origin at the repository it was cloned from and drop
# the clone's remote-tracking refs and tags, whose stale names can block that fetch.
git remote set-url origin "$REPO"
git for-each-ref --format='delete %(refname)' refs/remotes refs/tags | git update-ref --no-deref --stdin
git submodule update --init --filter=blob:none curobo IsaacLab maniflow-tb molmo2

SHA=$(git rev-parse --short HEAD)
TAG="toyblocks-isaac6:$SHA"
DESC="ref: $REF, commit: $SHA, isaaclab: namanpshah/IsaacLab@$(git -C IsaacLab rev-parse --short=8 HEAD)"
DESC="$DESC, curobo: $(git -C curobo rev-parse --short HEAD), maniflow-tb: $(git -C maniflow-tb rev-parse --short HEAD)"
DESC="$DESC, molmo2: $(git -C molmo2 rev-parse --short HEAD)"

DOCKER_BUILDKIT=1 docker build -f "$HERE/isaac6.dockerfile" -t "$TAG" .
docker image ls "$TAG"
echo "built $TAG"
echo "description: $DESC"
