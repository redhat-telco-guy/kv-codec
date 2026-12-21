#!/usr/bin/env bash
# setup_ocp_gpu.sh
# ─────────────────────────────────────────────────────────────────────────────
# NVIDIA GPU Operator setup for OCP 4.22 / RHEL 9.8.
#
# PREREQUISITES — GPU nodes must already exist on the cluster.
# Add them first with the ocp-setup-nvidia-gpu Makefile:
#   cd ~/Downloads/hetero-pd-lab/ocp-setup-nvidia-gpu
#   make add-nvidia-t4    # g4dn.xlarge — FLASH_ATTN / LBHNC (prefill)
#   make add-nvidia-l4    # g6.8xlarge  — FLASHINFER / LBNHC  (decode)
#   oc get nodes -l node-role.kubernetes.io/gpu   # wait until Ready
#
# WORKAROUNDS CAPTURED (learned the hard way on sandbox3508, Dec 2026):
#
#  1. OCP 4.22 / RHEL 9.8 kernel 5.14.0-687.69.1 removed two kernel symbols
#     that NVIDIA driver 550.x calls → compilation fails → use 570+ only.
#
#  2. GPU Operator v24.9.x ships driver 550 → use v26.7+ channel.
#
#  3. NGC API key / nvcr.io pull credentials DID NOT WORK reliably.
#     Workaround: useOpenKernelModules: true in ClusterPolicy.
#     Open kernel modules are publicly available — no NGC secret needed.
#
#  4. NFD (Node Feature Discovery) must be installed BEFORE GPU operator.
#
# USAGE (no NGC key needed):
#   bash setup_ocp_gpu.sh
#
# VERIFY SUCCESS:
#   oc get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
#   # → all GPU nodes should show "1"
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

GPU_OP_CHANNEL="${GPU_OP_CHANNEL:-v26.7}"
NFD_NS="openshift-nfd"
GPU_NS="nvidia-gpu-operator"

echo "=================================================="
echo " OCP GPU Operator Setup (OCP 4.22 / RHEL 9.8)"
echo "=================================================="
echo "GPU Operator channel : $GPU_OP_CHANNEL"
echo "Driver mode          : useOpenKernelModules (no NGC key required)"
echo ""

# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: Install NFD Operator
# NFD (Node Feature Discovery) scans nodes and adds feature.node.kubernetes.io/*
# labels. GPU Operator uses these to find GPU nodes and select correct drivers.
# ═══════════════════════════════════════════════════════════════════════════
echo "── STEP 1: Installing NFD Operator ──"

cat << 'EOF' | oc apply -f -
apiVersion: v1
kind: Namespace
metadata:
  name: openshift-nfd
---
apiVersion: operators.coreos.com/v1
kind: OperatorGroup
metadata:
  name: openshift-nfd
  namespace: openshift-nfd
spec:
  targetNamespaces:
  - openshift-nfd
---
apiVersion: operators.coreos.com/v1alpha1
kind: Subscription
metadata:
  name: nfd
  namespace: openshift-nfd
spec:
  channel: stable
  name: nfd
  source: redhat-operators
  sourceNamespace: openshift-marketplace
  installPlanApproval: Automatic
EOF

echo "Waiting for NFD operator to be ready (up to 3 min)..."
for i in $(seq 1 36); do
  PHASE=$(oc get csv -n "$NFD_NS" \
    -o jsonpath='{.items[?(@.spec.displayName=="Node Feature Discovery")].status.phase}' 2>/dev/null || true)
  if [ "$PHASE" = "Succeeded" ]; then
    echo "NFD operator ready."
    break
  fi
  printf "  Waiting... (%ds)\n" "$((i*5))"
  sleep 5
done

# Create NFD instance to start scanning nodes
cat << 'EOF' | oc apply -f -
apiVersion: nfd.openshift.io/v1
kind: NodeFeatureDiscovery
metadata:
  name: nfd-instance
  namespace: openshift-nfd
spec:
  operand:
    image: registry.redhat.io/openshift4/ose-node-feature-discovery-rhel9:v4.22
    servicePort: 12000
  workerConfig:
    configData: |
      core:
        sleepInterval: 60s
      sources:
        pci:
          deviceClassWhitelist:
          - "0300"
          - "0302"
          deviceLabelFields:
          - vendor
EOF

echo "NFD instance created. Waiting 90s for node labeling..."
sleep 90

# Verify NFD labels appeared
echo "NFD labels on first GPU node:"
GPU_NODE=$(oc get nodes -o jsonpath='{.items[*].metadata.name}' | tr ' ' '\n' | head -1)
oc get node "$GPU_NODE" -o json | python3 -c \
  "import sys,json; labels={k:v for k,v in json.load(sys.stdin)['metadata']['labels'].items() if 'feature.node' in k and ('kernel-version.full' in k or 'pci-10de' in k)}; [print(' ',k,'=',v) for k,v in sorted(labels.items())]"

# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: Install GPU Operator (certified, latest channel)
# Using v26.7+ because v24.9 ships driver 550 which fails on RHEL 9.8 kernel.
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo "── STEP 2: Installing GPU Operator (channel: $GPU_OP_CHANNEL) ──"

cat << EOF | oc apply -f -
apiVersion: v1
kind: Namespace
metadata:
  name: $GPU_NS
---
apiVersion: operators.coreos.com/v1
kind: OperatorGroup
metadata:
  name: nvidia-gpu-operator-group
  namespace: $GPU_NS
spec:
  targetNamespaces:
  - $GPU_NS
---
apiVersion: operators.coreos.com/v1alpha1
kind: Subscription
metadata:
  name: gpu-operator-certified
  namespace: $GPU_NS
spec:
  channel: "$GPU_OP_CHANNEL"
  name: gpu-operator-certified
  source: certified-operators
  sourceNamespace: openshift-marketplace
  installPlanApproval: Automatic
EOF

echo "Waiting for GPU Operator to be ready (up to 5 min)..."
for i in $(seq 1 60); do
  PHASE=$(oc get csv -n "$GPU_NS" \
    -o jsonpath='{.items[?(@.spec.displayName=="NVIDIA GPU Operator")].status.phase}' 2>/dev/null || true)
  if [ "$PHASE" = "Succeeded" ]; then
    CSV=$(oc get csv -n "$GPU_NS" \
      -o jsonpath='{.items[?(@.spec.displayName=="NVIDIA GPU Operator")].metadata.name}')
    echo "GPU Operator ready: $CSV"
    break
  fi
  printf "  Waiting... (%ds)\n" "$((i*5))"
  sleep 5
done

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: Create ClusterPolicy
# Key: useOpenKernelModules: true — uses public open-source NVIDIA kernel
# modules. No NGC credentials required. This is what worked on sandbox3508.
# WITH_WORKLOAD=false skips the workload validator pod (needs a running GPU
# workload to pass, which we don't have at install time).
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo "── STEP 3: Creating ClusterPolicy (useOpenKernelModules — no NGC key needed) ──"

cat << 'EOF' | oc apply -f -
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: gpu-cluster-policy
spec:
  operator:
    defaultRuntime: crio
    runtimeClass: nvidia
  daemonsets:
    priorityClassName: system-node-critical
    tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
  driver:
    enabled: true
    useOpenKernelModules: true
  toolkit:
    enabled: true
  devicePlugin:
    enabled: true
  dcgm:
    enabled: true
  dcgmExporter:
    enabled: true
  gfd:
    enabled: true
  migManager:
    enabled: false
  nodeStatusExporter:
    enabled: true
  validator:
    plugin:
      env:
      - name: WITH_WORKLOAD
        value: "false"
EOF

echo "ClusterPolicy created."
echo "  ✓ useOpenKernelModules: true — open-source kernel modules, no NGC pull secret needed"

# Give the GPU operator controller 90s to reconcile the DaemonSet spec
echo "Waiting 90s for GPU operator to reconcile DaemonSet with new ClusterPolicy..."
sleep 90

# Show what DaemonSet images were resolved
DRIVER_DS=$(oc get ds -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver-daemonset" | head -1 | awk '{print $1}' || true)
if [ -n "$DRIVER_DS" ]; then
  DS_IMAGES=$(oc get ds "$DRIVER_DS" -n "$GPU_NS" -o jsonpath='{.spec.template.spec.containers[*].image} {.spec.template.spec.initContainers[*].image}' 2>/dev/null || true)
  echo "DaemonSet images resolved:"
  echo "  $DS_IMAGES" | tr ' ' '\n' | sed 's/^/    /'
  echo ""
fi

# Restart any existing driver pods so they pick up the updated DaemonSet spec
EXISTING_DRIVER_PODS=$(oc get pods -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver-daemonset" | awk '{print $1}' || true)
if [ -n "$EXISTING_DRIVER_PODS" ]; then
  echo "Restarting driver pods to pick up updated DaemonSet spec..."
  echo "$EXISTING_DRIVER_PODS" | xargs oc delete pod -n "$GPU_NS" --wait=false &>/dev/null || true
  echo "Driver pods restarted."
fi

# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: Wait for driver daemonset pods to compile and load
# Compilation of NVIDIA kernel module takes 5-15 minutes.
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo "── STEP 5: Waiting for GPU driver installation (5-15 min) ──"
echo "NVIDIA kernel module is compiling on each GPU node..."
echo ""

TIMEOUT=1800  # 30 minutes — RHEL 9.8 kernel module compile can take 20-25 min
ELAPSED=0
INTERVAL=30
while [ $ELAPSED -lt $TIMEOUT ]; do
  TOTAL=$(oc get ds -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver-daemonset" | awk '{print $2}' | head -1)
  READY=$(oc get ds -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver-daemonset" | awk '{print $4}' | head -1)

  if [ -n "$TOTAL" ] && [ "$TOTAL" = "$READY" ] && [ "$TOTAL" != "0" ]; then
    echo "All $TOTAL driver pods ready!"
    break
  fi

  # With useOpenKernelModules, ImagePullBackOff should not occur (no nvcr.io pulls needed).
  # If it does, show diagnostics — but do NOT attempt NGC secret workarounds.
  PULL_ERRORS=$(oc get pods -n "$GPU_NS" 2>/dev/null | grep "nvidia-driver" | grep -c "ImagePullBackOff\|ErrImagePull" || true)
  if [ "$PULL_ERRORS" -gt 0 ]; then
    DRIVER_POD=$(oc get pods -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver" | head -1 | awk '{print $1}')
    if [ -n "$DRIVER_POD" ]; then
      echo "  ⚠ ImagePullBackOff on driver pod — showing diagnostics:"
      oc describe pod "$DRIVER_POD" -n "$GPU_NS" 2>/dev/null | grep -A 3 "Failed to pull\|ErrImage\|unauthorized\|denied" | head -6 | sed 's/^/    /'
    fi
  fi

  # Check for persistent compile errors (wrong driver version for kernel)
  ERRORS=$(oc get pods -n "$GPU_NS" 2>/dev/null | grep "nvidia-driver" | grep -c "CrashLoopBackOff" || true)
  if [ "$ERRORS" -gt 0 ] && [ $ELAPSED -gt 600 ]; then
    echo ""
    echo "ERROR: Driver pods CrashLoopBackOff — kernel module compile failed."
    echo "Check: oc logs -n $GPU_NS \$(oc get pods -n $GPU_NS | grep driver | head -1 | awk '{print \$1}') --all-containers | tail -30"
    exit 1
  fi

  # Show live pod states
  STATES=$(oc get pods -n "$GPU_NS" --no-headers 2>/dev/null | grep "nvidia-driver" | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')
  printf "  %ds elapsed — driver pods: %s/%s ready  [%s]\n" "$ELAPSED" "${READY:-?}" "${TOTAL:-?}" "$STATES"
  sleep $INTERVAL
  ELAPSED=$((ELAPSED + INTERVAL))
done

# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: Verify GPU resources are registered
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo "── STEP 6: Verifying GPU resources ──"
sleep 30  # Give device-plugin time to register resources

oc get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'

GPU_COUNT=$(oc get nodes -o jsonpath='{.items[*].status.allocatable.nvidia\.com/gpu}' 2>/dev/null | tr ' ' '\n' | grep -c "^1$" || true)
echo ""
echo "GPU nodes with nvidia.com/gpu=1: $GPU_COUNT"

if [ "$GPU_COUNT" -gt 0 ]; then
  echo ""
  echo "✅ GPU setup complete! $GPU_COUNT GPU(s) available."
  echo ""
  echo "Next steps:"
  echo "  NAMESPACE=kv-codec-demo bash deploy_vllm_pd.sh"
else
  echo ""
  echo "⚠️  GPU resources not yet registered. All pods may still be initializing."
  echo "Re-check in 2 minutes:"
  echo "  oc get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'"
fi
