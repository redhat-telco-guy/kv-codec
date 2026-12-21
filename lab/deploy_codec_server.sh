#!/usr/bin/env bash
# deploy_codec_server.sh
#
# Phase 1.5: Build and deploy the Go KV-Codec server to OCP.
#
# WHAT THIS DOES
# ─────────────────────────────────────────────────────────────────────────────
# Builds codec_server.go inside the OCP cluster (no local Go needed) using
# a binary BuildConfig, then deploys it as a Service in kv-codec-demo.
#
# The Go codec server replaces the Python/NumPy codec in the router pod:
#   - No GIL: goroutines handle concurrent requests in true parallel
#   - Tiled transpose: cache-friendly for large KV tensors (LLaMA-70B)
#   - Same API: Python server calls it via CODEC_URL env var, falls back to NumPy
#
# USAGE
#   ./deploy_codec_server.sh           # first deploy
#   ./deploy_codec_server.sh --rebuild # force rebuild (new Go source)
#   ./deploy_codec_server.sh --test    # run self-benchmark after deploy
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

NS="${NAMESPACE:-kv-codec-demo}"
APP="kv-codec-go-server"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REBUILD="${1:-}"

echo "=== Phase 1.5: Go KV-Codec Server Deploy ==="
echo "Namespace : $NS"
echo ""

# ── Step 1: Create BuildConfig (once) ────────────────────────────────────────
echo "── Ensuring BuildConfig ──"
cat << 'EOF' | oc apply -n "$NS" -f -
apiVersion: build.openshift.io/v1
kind: BuildConfig
metadata:
  name: kv-codec-go-server
  labels:
    app: kv-codec-go-server
spec:
  source:
    type: Binary
  strategy:
    type: Docker
    dockerStrategy:
      dockerfilePath: Dockerfile.codec
  output:
    to:
      kind: ImageStreamTag
      name: kv-codec-go-server:latest
---
apiVersion: image.openshift.io/v1
kind: ImageStream
metadata:
  name: kv-codec-go-server
  labels:
    app: kv-codec-go-server
spec:
  lookupPolicy:
    local: true
EOF

# ── Step 2: Build the image in-cluster ───────────────────────────────────────
if [[ "$REBUILD" == "--rebuild" ]] || ! oc get istag kv-codec-go-server:latest -n "$NS" &>/dev/null; then
  echo ""
  echo "── Building Go codec image in-cluster (uploads source, compiles in OCP) ──"
  echo "   (this takes ~60s — Go compiler runs inside the cluster)"
  oc start-build kv-codec-go-server \
    --from-dir="$SCRIPT_DIR" \
    --follow \
    -n "$NS"
else
  echo "   Image already built. Use --rebuild to force rebuild."
fi

# ── Step 3: Deploy ────────────────────────────────────────────────────────────
echo ""
echo "── Deploying Go codec server ──"
cat << EOF | oc apply -n "$NS" -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: $APP
  labels:
    app: $APP
spec:
  replicas: 1
  strategy:
    type: Recreate
  selector:
    matchLabels:
      app: $APP
  template:
    metadata:
      labels:
        app: $APP
    spec:
      containers:
      - name: go-codec
        image: image-registry.openshift-image-registry.svc:5000/$NS/kv-codec-go-server:latest
        imagePullPolicy: Always
        env:
        - name: PORT
          value: "9090"
        # GOMAXPROCS defaults to number of CPUs — Go will use all available cores
        ports:
        - containerPort: 9090
        readinessProbe:
          httpGet: { path: /health, port: 9090 }
          initialDelaySeconds: 5
          periodSeconds: 5
          failureThreshold: 3
        livenessProbe:
          httpGet: { path: /health, port: 9090 }
          initialDelaySeconds: 10
          periodSeconds: 15
        resources:
          # Go codec is CPU-bound: more CPUs = more parallel goroutines
          limits:   { memory: 2Gi, cpu: "4" }
          requests: { memory: 256Mi, cpu: "1" }
---
apiVersion: v1
kind: Service
metadata:
  name: $APP
  labels:
    app: $APP
spec:
  selector:
    app: $APP
  ports:
  - name: codec
    port: 9090
    targetPort: 9090
EOF

# ── Step 4: Wait for rollout ──────────────────────────────────────────────────
echo ""
echo "── Waiting for Go codec server to be ready ──"
oc rollout status deployment/"$APP" -n "$NS" --timeout=120s

echo ""
echo "── Wiring Python server to use Go codec ──"
# Patch the dashboard deployment to point CODEC_URL at the Go service
oc set env deployment/kv-codec-dashboard-v2 \
  CODEC_URL="http://${APP}:9090" \
  -n "$NS"
oc rollout status deployment/kv-codec-dashboard-v2 -n "$NS" --timeout=90s

# ── Step 5: Self-test ─────────────────────────────────────────────────────────
if [[ "${1:-}" == "--test" ]] || [[ "${2:-}" == "--test" ]]; then
  echo ""
  echo "── Running Go codec self-benchmark ──"
  POD=$(oc get pod -n "$NS" -l app="$APP" -o jsonpath='{.items[0].metadata.name}')

  echo "   Qwen2.5-0.5B (demo model — same as running live):"
  oc exec -n "$NS" "$POD" -- \
    wget -qO- 'http://localhost:9090/v1/codec/benchmark?model=qwen' \
    | python3 -m json.tool 2>/dev/null || echo "   (python3 not in Go pod — see metrics endpoint)"

  echo ""
  echo "   LLaMA-3-8B:"
  oc exec -n "$NS" "$POD" -- \
    wget -qO- 'http://localhost:9090/v1/codec/benchmark?model=llama8b' \
    | python3 -m json.tool 2>/dev/null || true

  echo ""
  echo "   LLaMA-3-70B:"
  oc exec -n "$NS" "$POD" -- \
    wget -qO- 'http://localhost:9090/v1/codec/benchmark?model=llama70b' \
    | python3 -m json.tool 2>/dev/null || true
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
CODEC_SVC="http://${APP}.${NS}.svc.cluster.local:9090"
echo "✅ Go codec server deployed!"
echo ""
echo "   Internal service : $CODEC_SVC"
echo "   Dashboard uses   : CODEC_URL=$CODEC_SVC (Python falls back to NumPy if unreachable)"
echo ""
echo "   Verify codec engine:"
echo "     oc exec -n $NS deploy/$APP -- wget -qO- http://localhost:9090/metrics"
echo ""
echo "   Check which engine the Python server is using:"
echo "     oc logs -n $NS deploy/kv-codec-dashboard-v2 | grep -i 'codec'"
echo ""
echo "   Run concurrency benchmark from the dashboard → Benchmark tab → Phase 1.5"
echo ""
echo "   To rebuild after editing codec_server.go:"
echo "     ./deploy_codec_server.sh --rebuild"
