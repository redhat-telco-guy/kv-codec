#!/usr/bin/env bash
# deploy_codec_benchmark.sh — Run the kv-codec benchmark suite as an OCP Job
#
# WHAT THIS TESTS:
#   1. Correctness: exact element-position checks of LBHNC↔LBNHC conversion,
#      lossless float16 roundtrip, no-op for same layout, unknown-layout passthrough.
#   2. Performance: P50/P90/P99 sweep across seq_len×heads×head_dim
#      (pure numpy, no GPU required — mirrors the Go codec math).
#   3. Mismatch Proof: computes attention MSE with and without codec —
#      proves corrupted output when codec is bypassed.
#   4. Value Proposition: cost analysis showing savings from T4+L4 heterogeneous
#      pools vs all-L4, with actual measured codec overhead.
#
# USAGE:
#   ./deploy_codec_benchmark.sh
#
# REQUIREMENTS:
#   - oc CLI logged in to the OCP cluster
#   - Namespace kv-codec-demo already exists (created by deploy_vllm_pd.sh)
#   - codec_benchmark_job.py in the same directory as this script
#
# OUTPUT:
#   Full benchmark log streamed to stdout. Job is deleted after completion.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NS="kv-codec-demo"
JOB_NAME="kv-codec-benchmark"
CM_NAME="kv-codec-benchmark-src"
BENCHMARK_PY="$SCRIPT_DIR/codec_benchmark_job.py"
TIMEOUT=300   # seconds to wait for Job completion

# ── Preflight ─────────────────────────────────────────────────────────────────
echo "── KV-Codec Benchmark ──────────────────────────────────────────────────"
echo "Namespace : $NS"
echo "Job       : $JOB_NAME"
echo ""

if [[ ! -f "$BENCHMARK_PY" ]]; then
  echo "ERROR: $BENCHMARK_PY not found — run from the kv-compact directory"
  exit 1
fi

if ! oc whoami &>/dev/null; then
  echo "ERROR: not logged in to OCP cluster (oc whoami failed)"
  exit 1
fi

# Ensure namespace exists
if ! oc get namespace "$NS" &>/dev/null; then
  echo "ERROR: namespace $NS does not exist — run deploy_vllm_pd.sh first"
  exit 1
fi

# ── Clean up any previous run ─────────────────────────────────────────────────
echo "── Cleaning up previous run (if any) ──"
oc delete job "$JOB_NAME" -n "$NS" --ignore-not-found=true
oc delete configmap "$CM_NAME" -n "$NS" --ignore-not-found=true
sleep 2

# ── Push ConfigMap ────────────────────────────────────────────────────────────
echo "── Pushing benchmark source as ConfigMap ──"
oc create configmap "$CM_NAME" \
  --from-file=benchmark.py="$BENCHMARK_PY" \
  -n "$NS"

# ── Create Job ────────────────────────────────────────────────────────────────
echo "── Creating Job ──"
cat <<EOF | oc apply -n "$NS" -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $JOB_NAME
  namespace: $NS
  labels:
    app: kv-codec-benchmark
spec:
  ttlSecondsAfterFinished: 600
  backoffLimit: 0
  template:
    metadata:
      labels:
        app: kv-codec-benchmark
    spec:
      restartPolicy: Never
      securityContext:
        runAsNonRoot: true
        seccompProfile:
          type: RuntimeDefault
      containers:
      - name: benchmark
        image: python:3.11-slim
        imagePullPolicy: IfNotPresent
        command: [sh, -c]
        args:
        - pip install numpy -q && python3 /app/benchmark.py
        env:
        - name: HOME
          value: /tmp
        - name: XDG_CONFIG_HOME
          value: /tmp/.config
        - name: XDG_CACHE_HOME
          value: /tmp/.cache
        - name: PYTHONUNBUFFERED
          value: "1"
        resources:
          requests:
            cpu: "2"
            memory: "2Gi"
          limits:
            cpu: "4"
            memory: "4Gi"
        securityContext:
          allowPrivilegeEscalation: false
          capabilities:
            drop: [ALL]
        volumeMounts:
        - name: src
          mountPath: /app/benchmark.py
          subPath: benchmark.py
      volumes:
      - name: src
        configMap:
          name: $CM_NAME
EOF

# ── Wait for pod to start ─────────────────────────────────────────────────────
echo ""
echo "── Waiting for benchmark pod to start ──"
ELAPSED=0
POD=""
while [[ -z "$POD" ]]; do
  sleep 3
  ELAPSED=$((ELAPSED + 3))
  POD=$(oc get pods -n "$NS" -l app=kv-codec-benchmark \
        --field-selector=status.phase!=Unknown \
        -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
  if [[ $ELAPSED -ge 60 ]]; then
    echo "ERROR: benchmark pod did not start within 60s"
    oc get pods -n "$NS" -l app=kv-codec-benchmark
    exit 1
  fi
done
echo "Pod: $POD"

# Wait for it to be running or completed
ELAPSED=0
while true; do
  PHASE=$(oc get pod "$POD" -n "$NS" -o jsonpath='{.status.phase}' 2>/dev/null || echo "Unknown")
  if [[ "$PHASE" == "Running" || "$PHASE" == "Succeeded" || "$PHASE" == "Failed" ]]; then
    break
  fi
  sleep 3
  ELAPSED=$((ELAPSED + 3))
  if [[ $ELAPSED -ge 120 ]]; then
    echo "ERROR: pod stuck in phase=$PHASE after 120s"
    oc describe pod "$POD" -n "$NS" | tail -30
    exit 1
  fi
done

# ── Stream logs ───────────────────────────────────────────────────────────────
echo ""
echo "── Benchmark output ────────────────────────────────────────────────────"
echo ""
oc logs -n "$NS" "$POD" -f 2>/dev/null || oc logs -n "$NS" "$POD"

# ── Check exit status ─────────────────────────────────────────────────────────
echo ""
JOB_STATUS=$(oc get job "$JOB_NAME" -n "$NS" \
  -o jsonpath='{.status.conditions[?(@.type=="Complete")].status}' 2>/dev/null || echo "Unknown")
JOB_FAILED=$(oc get job "$JOB_NAME" -n "$NS" \
  -o jsonpath='{.status.conditions[?(@.type=="Failed")].status}' 2>/dev/null || echo "")

# ── Cleanup ───────────────────────────────────────────────────────────────────
echo "── Cleaning up ──"
oc delete job "$JOB_NAME" -n "$NS" --ignore-not-found=true
oc delete configmap "$CM_NAME" -n "$NS" --ignore-not-found=true

# ── Result ────────────────────────────────────────────────────────────────────
echo ""
if [[ "$JOB_FAILED" == "True" ]]; then
  echo "❌ Benchmark FAILED — see output above for details"
  exit 1
else
  echo "✅ Benchmark complete"
fi
