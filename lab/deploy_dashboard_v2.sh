#!/usr/bin/env bash
# deploy_dashboard_v2.sh
#
# Deploys the KV-Codec P/D demo dashboard (v2) to OCP.
#
# WHAT THIS DASHBOARD DOES
# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — ⚡ Live Demo
#   Real GPU inference: T4 (prefill) → kv-codec → L4 (decode)
#   Per-request latency breakdown: Prefill ms / Codec Δt / Decode ms / Total
#
# Tab 2 — 📊 Benchmark
#   4-part codec test suite (runs in background thread, ~35s):
#   1. Correctness  — verifies transpose produces exact element positions
#   2. Mismatch Proof — MSE with vs without codec (proves codec is required)
#   3. Performance  — P50/P90/P99 sweep across seq_len × heads × head_dim
#   4. Value Prop   — Multi-tier AWS cost table: L4/A100/H100 decode clusters,
#                     each compared against T4 or A10G prefill split with codec.
#                     Plain-English explanations + concrete tensor examples throughout.
#   + Production Architecture diagram — 4 codec placement options (Prefill GPU,
#     CPU Router, In-flight DPU, Decode GPU) with pros/cons and when to use each.
#   + Corner Cases table — 9 scenarios (quantized KV, chunked prefill, tensor
#     parallel, prefix caching, speculative decoding) with ✓/⚠️/✗ status.
#
# Tab 3 — 🔌 GPU Lab
#   Plug-and-play different GPU cards (12 GPU types: NVIDIA/AMD/Intel)
#   Shows codec path for any prefill+decode pair, 10×10 compat matrix,
#   and fires a live test request through the actual T4+L4 backends.
#   + "Adding a New GPU" guide — 3-layer breakdown (GPU→layout map, transform
#     logic, compute backend) showing what requires a config change only vs a
#     full rebuild. Includes per-GPU decision table (H100/A100/MI300X/Gaudi/etc)
#     and callout cards for today's config-only path vs Phase 2 GPU codec.
#
# PREREQUISITES
#   - Namespace and vLLM must already be up (run deploy_vllm_pd.sh first)
#   - oc CLI logged in to the cluster
#
# USAGE
#   ./deploy_dashboard_v2.sh           # full deploy (first time or after infra change)
#   ./deploy_dashboard_v2.sh --update  # push HTML+server changes only (fast, ~30s)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

NS="${NAMESPACE:-kv-codec-demo}"
APP="kv-codec-dashboard-v2"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

T4_SVC="http://vllm-prefill-t4:8000"
L4_SVC="http://vllm-decode-l4:8000"

# ── Quick-update mode (--update flag) ────────────────────────────────────────
# Pushes HTML + server changes without touching Service/Route/Deployment spec.
# Use this for iterating on dashboard_v2.html or server_v2.py changes.
if [[ "${1:-}" == "--update" ]]; then
  echo "=== KV-Codec Dashboard v2 — Quick Update ==="
  echo "Namespace : $NS"
  echo ""
  echo "── Ensuring RBAC (codec-scaler) ──"
  cat << EOF | oc apply -n "$NS" -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: codec-scaler
  namespace: $NS
rules:
- apiGroups: ["apps"]
  resources: ["deployments", "deployments/scale"]
  verbs: ["get", "patch", "update"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: codec-scaler
  namespace: $NS
subjects:
- kind: ServiceAccount
  name: default
  namespace: $NS
roleRef:
  kind: Role
  name: codec-scaler
  apiGroup: rbac.authorization.k8s.io
EOF
  echo "── Pushing ConfigMaps ──"
  oc create configmap kv-codec-server-v2 \
    --from-file=server.py="$SCRIPT_DIR/server_v2.py" \
    -n "$NS" --dry-run=client -o yaml | oc apply -n "$NS" -f -

  oc create configmap kv-codec-html-v2 \
    --from-file=dashboard.html="$SCRIPT_DIR/dashboard_v2.html" \
    -n "$NS" --dry-run=client -o yaml | oc apply -n "$NS" -f -

  echo "── Rolling restart ──"
  oc rollout restart deployment/"$APP" -n "$NS"
  oc rollout status  deployment/"$APP" -n "$NS" --timeout=90s

  echo ""
  URL=$(oc get route "$APP" -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "pending")
  echo "✅ Update live: https://$URL"
  exit 0
fi

# ── Full deploy ───────────────────────────────────────────────────────────────
echo "=== KV-Codec Dashboard v2 Full Deploy ==="
echo ""
echo "── Ensuring PVC for GPU registry persistence ──"
cat << EOF | oc apply -n "$NS" -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: kv-codec-registry-pvc
  labels:
    app: $APP
spec:
  accessModes:
  - ReadWriteOnce
  resources:
    requests:
      storage: 100Mi
EOF
echo "Namespace : $NS"
echo "T4 vLLM   : $T4_SVC"
echo "L4 vLLM   : $L4_SVC"
echo ""

# ── RBAC — allow dashboard pod to scale the Go codec deployment ──────────────
# Required for the "⇄ Switch to NumPy + Re-run" button in the Benchmark tab.
# The dashboard calls POST /api/codec/engine → Python server patches the
# kv-codec-go-server deployment scale via the in-cluster Kubernetes API.
echo "── Applying RBAC (codec-scaler) ──"
cat << EOF | oc apply -n "$NS" -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: codec-scaler
  namespace: $NS
rules:
- apiGroups: ["apps"]
  resources: ["deployments", "deployments/scale"]
  verbs: ["get", "patch", "update"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: codec-scaler
  namespace: $NS
subjects:
- kind: ServiceAccount
  name: default
  namespace: $NS
roleRef:
  kind: Role
  name: codec-scaler
  apiGroup: rbac.authorization.k8s.io
EOF

# ── ConfigMaps ───────────────────────────────────────────────────────────────
echo "── Pushing ConfigMaps ──"
oc create configmap kv-codec-server-v2 \
  --from-file=server.py="$SCRIPT_DIR/server_v2.py" \
  -n "$NS" --dry-run=client -o yaml | oc apply -n "$NS" -f -

oc create configmap kv-codec-html-v2 \
  --from-file=dashboard.html="$SCRIPT_DIR/dashboard_v2.html" \
  -n "$NS" --dry-run=client -o yaml | oc apply -n "$NS" -f -

# ── Deployment + Service + Route ─────────────────────────────────────────────
echo "── Deploying server ──"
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
    type: Recreate          # avoid two pods racing over the same ConfigMap mount
  selector:
    matchLabels:
      app: $APP
  template:
    metadata:
      labels:
        app: $APP
    spec:
      containers:
      - name: dashboard
        image: python:3.11-slim
        command: [sh, -c]
        args:
        # pip installs to /tmp (OCP non-root: / is read-only)
        # PYTHONPATH makes the install visible to Python
        - pip install numpy --target=/tmp/pkgs -q && PYTHONPATH=/tmp/pkgs python3 -u /app/server.py
        env:
        - name: T4_URL
          value: "$T4_SVC"
        - name: L4_URL
          value: "$L4_SVC"
        - name: PORT
          value: "8080"
        - name: MODEL
          value: "Qwen/Qwen2.5-0.5B"
        # OCP non-root fix: Python tries to write to /.config and fails
        - name: HOME
          value: /tmp
        - name: XDG_CONFIG_HOME
          value: /tmp/.config
        - name: XDG_CACHE_HOME
          value: /tmp/.cache
        # GPU registry persistence — JSON file on PVC survives pod restarts
        - name: REGISTRY_FILE
          value: /data/gpu-registry.json
        ports:
        - containerPort: 8080
        volumeMounts:
        - name: server
          mountPath: /app/server.py
          subPath: server.py
        - name: html
          mountPath: /app/dashboard.html
          subPath: dashboard.html
        - name: registry-data
          mountPath: /data
        readinessProbe:
          httpGet: { path: /api/status, port: 8080 }
          initialDelaySeconds: 10
          periodSeconds: 10
          failureThreshold: 6
        resources:
          # 512Mi needed: numpy benchmark sweeps 126 configs (seq×heads×dim)
          # each holding float16 tensors in memory simultaneously
          limits:   { memory: 512Mi, cpu: "1" }
          requests: { memory: 256Mi, cpu: 200m }
      volumes:
      - name: server
        configMap: { name: kv-codec-server-v2 }
      - name: html
        configMap: { name: kv-codec-html-v2 }
      - name: registry-data
        persistentVolumeClaim:
          claimName: kv-codec-registry-pvc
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
  - port: 8080
    targetPort: 8080
---
apiVersion: route.openshift.io/v1
kind: Route
metadata:
  name: $APP
  labels:
    app: $APP
  annotations:
    # Benchmark tab runs ~35s; vLLM inference can take up to 90s.
    # Default HAProxy timeout is 60s — increase to avoid 504 on long requests.
    haproxy.router.openshift.io/timeout: 180s
spec:
  to:
    kind: Service
    name: $APP
  port:
    targetPort: 8080
  tls:
    termination: edge
    insecureEdgeTerminationPolicy: Redirect
EOF

# ── Wait for rollout ──────────────────────────────────────────────────────────
echo ""
echo "── Waiting for rollout ──"
oc rollout status deployment/"$APP" -n "$NS" --timeout=180s

# ── Print URL ─────────────────────────────────────────────────────────────────
echo ""
URL=$(oc get route "$APP" -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "pending")
echo "✅ Dashboard deployed!"
echo ""
echo "   URL : https://$URL"
echo ""
echo "   Tab 1 ⚡ Live Demo  — click Tiny/Small/Medium/Large/Burst to send real GPU traffic"
echo "   Tab 2 📊 Benchmark  — click '▶ Run Benchmark' (~35s) for correctness + perf + cost"
echo "   Tab 3 🔌 GPU Lab    — pick any GPU pair to see codec path and fire a live test"
echo ""
echo "Note: vLLM pods take 5–15 min to download the model on a fresh cluster."
echo "      Dashboard will show T4/L4 as unhealthy until vLLM is ready."
echo "      Check status: oc get pods -n $NS"
echo ""
echo "Quick-update after editing HTML/server:"
echo "  ./deploy_dashboard_v2.sh --update"
