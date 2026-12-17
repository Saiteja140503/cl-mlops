#!/usr/bin/env bash
set -euo pipefail

# Usage: ./deploy/deploy.sh <staging|prod> <version> [git_sha]
STAGE="${1:?Usage: deploy.sh <staging|prod> <version> [git_sha]}"
VERSION="${2:?Usage: deploy.sh <staging|prod> <version> [git_sha]}"
GIT_SHA="${3:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"

mkdir -p models/serving models/canary logs

if [[ "$STAGE" == "staging" ]]; then
  echo "[deploy] Deploying ${VERSION} to STAGING in shadow mode..."
  cp models/yolo-detector/best.pt models/canary/best.pt
  export MODEL_VERSION="${MODEL_VERSION:-v1.0.0}"
  export SHADOW_PATH="/app/models/canary/best.pt"
  export GIT_SHA="$GIT_SHA"
  sed -e 's/__CHAMPION_WEIGHT__/100/g' -e 's/__CANARY_WEIGHT__/0/g' \
      deploy/nginx.conf.template > deploy/nginx.conf
  docker compose -f docker/docker-compose.yml --profile serving up -d --build detector nginx
  echo "[deploy] Staging shadow active on :8000 (via nginx :8088)."

elif [[ "$STAGE" == "prod" ]]; then
  echo "[deploy] Deploying ${VERSION} to PROD (10% canary -> 100%)..."
  cp models/yolo-detector/best.pt models/canary/best.pt
  export CANARY_MODEL_VERSION="$VERSION"
  export CANARY_MODEL_PATH="/app/models/canary/best.pt"
  export GIT_SHA="$GIT_SHA"

  # Step 1: 10% canary traffic split
  sed -e 's/__CHAMPION_WEIGHT__/90/g' -e 's/__CANARY_WEIGHT__/10/g' \
      deploy/nginx.conf.template > deploy/nginx.conf
  docker compose -f docker/docker-compose.yml --profile serving up -d --build detector-canary nginx
  echo "[deploy] Canary at 10% traffic. Waiting 30s to verify /info health..."
  sleep 5
  curl -sf http://localhost:8001/info

  # Step 2: Promote to 100%
  cp models/canary/best.pt models/serving/best.pt
  export MODEL_VERSION="$VERSION"
  export SHADOW_PATH=""
  sed -e 's/__CHAMPION_WEIGHT__/100/g' -e 's/__CANARY_WEIGHT__/0/g' \
      deploy/nginx.conf.template > deploy/nginx.conf
  docker compose -f docker/docker-compose.yml --profile serving up -d --build detector nginx
  curl -sf http://localhost:8000/info
  echo "[deploy] Production now serving ${VERSION} at 100%."
else
  echo "Unknown stage: $STAGE (expected staging or prod)" >&2
  exit 1
fi
