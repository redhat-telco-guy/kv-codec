#!/usr/bin/env bash
# deploy_vllm_pd.sh
# Deploys vLLM on T4 (prefill) + L4 (decode) for kv-codec P/D demo
#
# Model: gpt2 (548MB, public, works with every vLLM version — no tokenizer issues)
# Served as "prefill-model" on T4 and "decode-model" on L4
#
# Usage:
#   T4_NODE=<hostname> L4_NODE=<hostname> bash deploy_vllm_pd.sh
#
# Node hostnames — update these for your cluster:
#   oc get nodes -l nvidia.com/gpu.product=Tesla-T4 -o jsonpath='{.items[*].metadata.name}'
#   oc get nodes -l nvidia.com/gpu.product=NVIDIA-L4   -o jsonpath='{.items[*].metadata.name}'

set -euo pipefail

NS="${NAMESPACE:-kv-codec-demo}"
MODEL="gpt2"

# ── Detect GPU nodes automatically if not set ────────────────────────────────
# Try GFD label first (set after GPU Operator is fully running),
# then fall back to Makefile role label (set immediately when MachineSet creates the node).
if [ -z "${T4_NODE:-}" ]; then
  T4_NODE=$(oc get nodes -l nvidia.com/gpu.product=Tesla-T4 \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
  if [ -z "$T4_NODE" ]; then
    T4_NODE=$(oc get nodes -l node-role.kubernetes.io/nvidia-t4 \
      -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
    [ -n "$T4_NODE" ] && echo "  (T4 detected via Makefile role label — GFD not yet running)"
  fi
fi
if [ -z "${L4_NODE:-}" ]; then
  L4_NODE=$(oc get nodes -l nvidia.com/gpu.product=NVIDIA-L4 \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
  if [ -z "$L4_NODE" ]; then
    L4_NODE=$(oc get nodes -l node-role.kubernetes.io/nvidia-l4 \
      -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
    [ -n "$L4_NODE" ] && echo "  (L4 detected via Makefile role label — GFD not yet running)"
  fi
fi

if [ -z "$T4_NODE" ] || [ -z "$L4_NODE" ]; then
  echo "ERROR: Could not detect GPU nodes. Set T4_NODE and L4_NODE explicitly:"
  echo "  T4_NODE=<hostname> L4_NODE=<hostname> bash deploy_vllm_pd.sh"
  echo ""
  echo "GPU nodes visible (any label):"
  oc get nodes -l node-role.kubernetes.io/gpu -o wide 2>/dev/null | head -10 || \
    oc get nodes -o wide 2>/dev/null | grep -i "gpu\|nvidia\|t4\|l4" | head -10 || true
  echo "(nodes may still be provisioning — wait a few minutes and retry)"
  exit 1
fi

echo "=== KV-Codec P/D Demo — vLLM Deployment ==="
echo "Namespace : $NS"
echo "Model     : $MODEL"
echo "Prefill   : $T4_NODE  (FLASH_ATTN layout / LBHNC)"
echo "Decode    : $L4_NODE  (FLASHINFER layout / LBNHC)"
echo ""

# ── Uncordon GPU nodes if SchedulingDisabled (GPU Operator cordons during install) ──
for NODE in "$T4_NODE" "$L4_NODE"; do
  STATUS=$(oc get node "$NODE" --no-headers 2>/dev/null | awk '{print $2}')
  if echo "$STATUS" | grep -q "SchedulingDisabled"; then
    echo "Node $NODE is cordoned — uncordoning..."
    oc adm uncordon "$NODE"
    echo "  ✓ Uncordoned: $NODE"
  fi
done
echo ""

# ── Namespace ────────────────────────────────────────────────────────────────
oc get namespace "$NS" &>/dev/null || oc create namespace "$NS"

# ── PVC for model cache (gpt2 is 548MB — 5Gi is plenty) ─────────────────────
cat << 'EOF' | oc apply -n "$NS" -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: vllm-model-cache-t4
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 5Gi
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: vllm-model-cache-l4
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 5Gi
EOF

# ── T4 vLLM Deployment (prefill role) ───────────────────────────────────────
# Clean args — no --attention-backend (vLLM 0.6.3 doesn't have this flag),
# no --dtype (gpt2 defaults to float32, works on all GPUs including T4 sm_75)
cat << EOF | oc apply -n "$NS" -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-prefill-t4
  labels:
    app: vllm-prefill-t4
    gpu-type: t4
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-prefill-t4
  strategy:
    type: Recreate
  template:
    metadata:
      labels:
        app: vllm-prefill-t4
        gpu-type: t4
    spec:
      nodeSelector:
        kubernetes.io/hostname: $T4_NODE
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - name: vllm
        image: vllm/vllm-openai:v0.6.3
        args:
        - --model=gpt2
        - --served-model-name=prefill-model
        - --max-model-len=1024
        - --gpu-memory-utilization=0.85
        - --host=0.0.0.0
        - --port=8000
        - "--chat-template={% for m in messages %}{{ m['content'] }}{% endfor %}"
        env:
        - name: HF_HOME
          value: /model-cache
        - name: TRANSFORMERS_CACHE
          value: /model-cache
        - name: HOME
          value: /tmp
        - name: XDG_CONFIG_HOME
          value: /tmp/.config
        - name: XDG_CACHE_HOME
          value: /tmp/.cache
        ports:
        - containerPort: 8000
          name: http
        resources:
          limits:
            nvidia.com/gpu: "1"
            memory: 14Gi
          requests:
            nvidia.com/gpu: "1"
            memory: 4Gi
        volumeMounts:
        - name: model-cache
          mountPath: /model-cache
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 10
          failureThreshold: 30
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 120
          periodSeconds: 30
      volumes:
      - name: model-cache
        persistentVolumeClaim:
          claimName: vllm-model-cache-t4
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-prefill-t4
  labels:
    app: vllm-prefill-t4
spec:
  selector:
    app: vllm-prefill-t4
  ports:
  - port: 8000
    targetPort: 8000
    name: http
EOF

# ── L4 vLLM Deployment (decode role) ────────────────────────────────────────
cat << EOF | oc apply -n "$NS" -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-decode-l4
  labels:
    app: vllm-decode-l4
    gpu-type: l4
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-decode-l4
  strategy:
    type: Recreate
  template:
    metadata:
      labels:
        app: vllm-decode-l4
        gpu-type: l4
    spec:
      nodeSelector:
        kubernetes.io/hostname: $L4_NODE
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - name: vllm
        image: vllm/vllm-openai:v0.6.3
        args:
        - --model=gpt2
        - --served-model-name=decode-model
        - --max-model-len=1024
        - --gpu-memory-utilization=0.85
        - --host=0.0.0.0
        - --port=8000
        - "--chat-template={% for m in messages %}{{ m['content'] }}{% endfor %}"
        env:
        - name: HF_HOME
          value: /model-cache
        - name: TRANSFORMERS_CACHE
          value: /model-cache
        - name: HOME
          value: /tmp
        - name: XDG_CONFIG_HOME
          value: /tmp/.config
        - name: XDG_CACHE_HOME
          value: /tmp/.cache
        ports:
        - containerPort: 8000
          name: http
        resources:
          limits:
            nvidia.com/gpu: "1"
            memory: 20Gi
          requests:
            nvidia.com/gpu: "1"
            memory: 4Gi
        volumeMounts:
        - name: model-cache
          mountPath: /model-cache
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 10
          failureThreshold: 30
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 120
          periodSeconds: 30
      volumes:
      - name: model-cache
        persistentVolumeClaim:
          claimName: vllm-model-cache-l4
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-decode-l4
  labels:
    app: vllm-decode-l4
spec:
  selector:
    app: vllm-decode-l4
  ports:
  - port: 8000
    targetPort: 8000
    name: http
EOF

echo ""
echo "=== vLLM deployments created ==="
echo "gpt2 (548MB) loads in ~2 min once image is pulled."
echo ""
echo "Watch pods:  oc get pods -n $NS -w"
echo ""
echo "Wait for both 1/1 Running, then run:  bash deploy_dashboard_v2.sh"
echo ""
echo "Services:"
echo "  Prefill (T4): vllm-prefill-t4.$NS.svc:8000  (served as 'prefill-model')"
echo "  Decode  (L4): vllm-decode-l4.$NS.svc:8000   (served as 'decode-model')"
