#!/usr/bin/env bash
# rebuild_cluster.sh
# ─────────────────────────────────────────────────────────────────────────────
# Master rebuild script — spins up the entire kv-codec P/D demo on a fresh
# OCP cluster from zero.
#
# PRE-REQUISITE — Add GPU nodes first (before running this script):
#   cd ~/Downloads/hetero-pd-lab/ocp-setup-nvidia-gpu
#   make add-nvidia-t4    # g4dn.xlarge — FLASH_ATTN / LBHNC (prefill)
#   make add-nvidia-l4    # g6.8xlarge  — FLASHINFER / LBNHC  (decode)
#   oc get nodes -l node-role.kubernetes.io/gpu   # wait until both Ready
#
# NO NGC KEY NEEDED — setup_ocp_gpu.sh uses useOpenKernelModules (public
# open-source NVIDIA kernel modules). The ngc-secret approach failed on
# sandbox3508 with persistent ImagePullBackOff and was abandoned.
#
# USAGE:
#   bash rebuild_cluster.sh              # full rebuild (all 5 steps)
#   bash rebuild_cluster.sh --from 3     # resume from step 3 (skips 1–2)
#   bash rebuild_cluster.sh --skip-gpu   # skip step 1 (GPU Operator already up)
#   bash rebuild_cluster.sh --update     # day-2: redeploy dashboard+codec only
#
# STEPS:
#   1. GPU Operator + NFD  (setup_ocp_gpu.sh)       ~25–35 min
#   2. vLLM P/D pods       (deploy_vllm_pd.sh)      ~10–20 min
#   3. Dashboard           (deploy_dashboard_v2.sh)  ~2 min
#   4. Go codec server     (deploy_codec_server.sh)  ~3 min
#   4b. Expose Go Route    (oc commands, automated)  ~1 min
#   5. Smoke test          (end-to-end curl checks)  ~1 min
#
# NOTES:
#   • OCP version ≠ 4.22? Edit NFD image tag in setup_ocp_gpu.sh first.
#   • GPU labels differ from Tesla-T4 / NVIDIA-L4?  Set T4_NODE + L4_NODE.
#   • All resources land in namespace: kv-codec-demo
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NS="kv-codec-demo"
START_FROM=1
SKIP_GPU=false
UPDATE_ONLY=false

# ── Parse flags ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --from)       START_FROM="$2"; shift 2 ;;
    --skip-gpu)   SKIP_GPU=true; shift ;;
    --update)     UPDATE_ONLY=true; shift ;;
    --help|-h)
      sed -n '/^# USAGE:/,/^# ─/p' "$0" | head -20
      exit 0 ;;
    *) echo "Unknown flag: $1"; exit 1 ;;
  esac
done

# ── Helpers ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

banner() { echo -e "\n${BOLD}${CYAN}══ $* ══${RESET}"; }
ok()     { echo -e "${GREEN}✅ $*${RESET}"; }
warn()   { echo -e "${YELLOW}⚠️  $*${RESET}"; }
die()    { echo -e "${RED}❌ $*${RESET}"; exit 1; }
skip()   { echo -e "  ⏩ Skipping: $*"; }

run_step() {
  local step="$1"; shift
  if [[ "$step" -lt "$START_FROM" ]]; then
    skip "Step $step (--from $START_FROM)"
    return
  fi
  "$@"
}

# ── Pre-flight checks ─────────────────────────────────────────────────────────
banner "Pre-flight checks"

command -v oc &>/dev/null || die "'oc' CLI not found. Install it and log in first."

if ! oc whoami &>/dev/null; then
  die "Not logged in to OCP. Run: oc login --token=... --server=https://api.<cluster>:6443"
fi

CLUSTER_API=$(oc whoami --show-server)
CURRENT_USER=$(oc whoami)
echo "  Cluster : $CLUSTER_API"
echo "  User    : $CURRENT_USER"

# Verify cluster-admin
if ! oc auth can-i '*' '*' --all-namespaces &>/dev/null; then
  warn "May not have cluster-admin. Some steps (GPU Operator, RBAC) may fail."
fi

ok "Pre-flight passed"

# ── UPDATE-ONLY mode ──────────────────────────────────────────────────────────
if [[ "$UPDATE_ONLY" == "true" ]]; then
  banner "Update mode — redeploying dashboard + codec only"

  echo "→ Pushing dashboard changes..."
  cd "$SCRIPT_DIR"
  ./deploy_dashboard_v2.sh --update

  echo "→ Rebuilding Go codec..."
  ./deploy_codec_server.sh --rebuild

  # Re-wire CODEC_EXTERNAL_URL in case it was lost
  GO_ROUTE=$(oc get route kv-codec-go-server -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
  if [[ -n "$GO_ROUTE" ]]; then
    oc set env deployment/kv-codec-dashboard-v2 \
      CODEC_EXTERNAL_URL="https://$GO_ROUTE" \
      -n "$NS" >/dev/null
    ok "CODEC_EXTERNAL_URL re-wired → https://$GO_ROUTE"
  else
    warn "Go codec Route not found — run Step 4b manually or run this script without --update"
  fi

  DASH_URL=$(oc get route kv-codec-dashboard-v2 -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
  echo ""
  ok "Update complete"
  [[ -n "$DASH_URL" ]] && echo -e "  Dashboard: ${BOLD}https://$DASH_URL${RESET}"
  exit 0
fi

# ── STEP 1: GPU Operator + NFD ────────────────────────────────────────────────
step1_gpu() {
  banner "Step 1 / 5 — GPU Operator + NFD (~25–35 min)"

  if [[ "$SKIP_GPU" == "true" ]]; then
    skip "GPU Operator (--skip-gpu)"
    return
  fi

  # Verify GPU nodes exist — the Makefile step must have been done first
  GPU_NODES=$(oc get nodes -l node-role.kubernetes.io/gpu --no-headers 2>/dev/null | wc -l | tr -d ' ')
  if [[ "$GPU_NODES" -eq 0 ]]; then
    echo ""
    warn "No GPU nodes found (node-role.kubernetes.io/gpu label missing)."
    echo "  You need to add GPU nodes first using the ocp-setup-nvidia-gpu Makefile:"
    echo ""
    echo "    cd ~/Downloads/hetero-pd-lab/ocp-setup-nvidia-gpu"
    echo "    make add-nvidia-t4    # g4dn.xlarge — FLASH_ATTN prefill node"
    echo "    make add-nvidia-l4    # g6.8xlarge  — FLASHINFER decode node"
    echo "    oc get nodes -l node-role.kubernetes.io/gpu   # wait until Ready"
    echo ""
    echo "  Then re-run: bash rebuild_cluster.sh --from 1"
    echo "  (or --from 2 if GPU Operator finishes installing on its own)"
    die "GPU nodes not ready. Run Makefile step first."
  fi
  echo "  Found $GPU_NODES GPU node(s) — proceeding with GPU Operator install."

  # Check if GPU Operator is already healthy
  if oc get clusterpolicy gpu-cluster-policy -n nvidia-gpu-operator &>/dev/null 2>&1; then
    GPU_COUNT=$(oc get nodes -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' 2>/dev/null | grep -c "^1$" || echo 0)
    if [[ "$GPU_COUNT" -gt 0 ]]; then
      ok "GPU Operator already up — $GPU_COUNT GPU node(s) ready. Skipping reinstall."
      return
    fi
    warn "GPU Operator exists but GPUs not ready — reinstalling..."
  fi

  cd "$SCRIPT_DIR"
  bash setup_ocp_gpu.sh

  ok "Step 1 — GPU Operator + NFD done"
}

# ── STEP 2: vLLM P/D pods ─────────────────────────────────────────────────────
step2_vllm() {
  banner "Step 2 / 5 — vLLM P/D pods (~10–20 min)"

  # Check if vLLM pods are already running
  T4_RUNNING=$(oc get pods -n "$NS" -l app=vllm-prefill-t4 --field-selector=status.phase=Running --no-headers 2>/dev/null | wc -l | tr -d ' ')
  L4_RUNNING=$(oc get pods -n "$NS" -l app=vllm-decode-l4  --field-selector=status.phase=Running --no-headers 2>/dev/null | wc -l | tr -d ' ')

  if [[ "$T4_RUNNING" -gt 0 && "$L4_RUNNING" -gt 0 ]]; then
    ok "vLLM already running (T4: $T4_RUNNING pod, L4: $L4_RUNNING pod). Skipping."
    return
  fi

  cd "$SCRIPT_DIR"
  bash deploy_vllm_pd.sh

  echo "  Waiting for both vLLM pods to be Ready (this downloads gpt2 ~548MB)..."
  oc rollout status deployment/vllm-prefill-t4 -n "$NS" --timeout=600s
  oc rollout status deployment/vllm-decode-l4  -n "$NS" --timeout=600s

  ok "Step 2 — vLLM P/D pods ready"
}

# ── STEP 3: Dashboard ─────────────────────────────────────────────────────────
step3_dashboard() {
  banner "Step 3 / 5 — Dashboard (~2 min)"

  cd "$SCRIPT_DIR"
  ./deploy_dashboard_v2.sh

  DASH_URL=$(oc get route kv-codec-dashboard-v2 -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
  ok "Step 3 — Dashboard deployed"
  [[ -n "$DASH_URL" ]] && echo "  URL: https://$DASH_URL"
}

# ── STEP 4: Go codec server ────────────────────────────────────────────────────
step4_codec() {
  banner "Step 4 / 5 — Go codec server (~3 min)"

  cd "$SCRIPT_DIR"
  ./deploy_codec_server.sh

  echo ""
  echo "  Verifying Go codec health..."
  sleep 5
  HEALTH=$(oc exec -n "$NS" deploy/kv-codec-go-server -- wget -qO- http://localhost:9090/health 2>/dev/null || echo "")
  if echo "$HEALTH" | grep -q '"status":"ok"'; then
    ok "Go codec in-pod health: $HEALTH"
  else
    warn "Health check inconclusive (pod may still be starting). Check: oc get pods -n $NS"
  fi

  ok "Step 4 — Go codec server deployed"
}

# ── STEP 4b: Expose Route + wire CODEC_EXTERNAL_URL ───────────────────────────
step4b_route() {
  banner "Step 4b / 5 — Go codec Route + CORS + CODEC_EXTERNAL_URL"

  # Check if Route already exists
  EXISTING=$(oc get route kv-codec-go-server -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
  if [[ -n "$EXISTING" ]]; then
    warn "Route already exists: https://$EXISTING — skipping oc expose"
  else
    echo "  Exposing Go codec service as OCP Route..."
    oc expose svc kv-codec-go-server -n "$NS"
  fi

  # Ensure TLS (edge termination)
  echo "  Patching Route for edge TLS termination..."
  oc patch route kv-codec-go-server -n "$NS" --type=merge \
    -p '{"spec":{"tls":{"termination":"edge","insecureEdgeTerminationPolicy":"Redirect"}}}'

  GO_ROUTE=$(oc get route kv-codec-go-server -n "$NS" -o jsonpath='{.spec.host}')
  echo "  Go codec Route: https://$GO_ROUTE"

  # Verify CORS on new Route (may need a pod restart if CORS middleware isn't in binary)
  echo "  Checking CORS preflight on https://$GO_ROUTE/v1/codec ..."
  CORS_STATUS=$(curl -sk -o /dev/null -w "%{http_code}" -X OPTIONS "https://$GO_ROUTE/v1/codec" \
    -H "Origin: https://dashboard.example.com" \
    -H "Access-Control-Request-Method: POST" || echo "000")

  if [[ "$CORS_STATUS" == "204" ]]; then
    ok "CORS preflight → 204 ✓"
  elif [[ "$CORS_STATUS" == "405" ]]; then
    warn "CORS preflight → 405 (old binary without CORS middleware). Restarting pod..."
    oc rollout restart deployment/kv-codec-go-server -n "$NS"
    oc rollout status deployment/kv-codec-go-server -n "$NS" --timeout=90s
    CORS_STATUS2=$(curl -sk -o /dev/null -w "%{http_code}" -X OPTIONS "https://$GO_ROUTE/v1/codec" \
      -H "Origin: https://dashboard.example.com" \
      -H "Access-Control-Request-Method: POST" || echo "000")
    if [[ "$CORS_STATUS2" == "204" ]]; then
      ok "CORS preflight → 204 ✓ (after restart)"
    else
      warn "CORS still not 204 (got $CORS_STATUS2). Check codec_server.go has corsMiddleware()."
    fi
  elif [[ "$CORS_STATUS" == "503" ]]; then
    warn "Route returned 503 — OCP router may still be syncing. Wait 30s and retry:"
    echo "  curl -sk -o /dev/null -w '%{http_code}' -X OPTIONS https://$GO_ROUTE/v1/codec \\"
    echo "    -H 'Origin: https://x.com' -H 'Access-Control-Request-Method: POST'"
  else
    warn "CORS preflight returned HTTP $CORS_STATUS (expected 204). May be a transient issue."
  fi

  # Wire CODEC_EXTERNAL_URL into dashboard pod
  echo "  Wiring CODEC_EXTERNAL_URL into dashboard deployment..."
  oc set env deployment/kv-codec-dashboard-v2 \
    CODEC_EXTERNAL_URL="https://$GO_ROUTE" \
    -n "$NS"
  oc rollout status deployment/kv-codec-dashboard-v2 -n "$NS" --timeout=90s
  ok "CODEC_EXTERNAL_URL set → https://$GO_ROUTE"

  ok "Step 4b — Route + CORS + CODEC_EXTERNAL_URL wired"
}

# ── STEP 5: Smoke test ────────────────────────────────────────────────────────
step5_smoke() {
  banner "Step 5 / 5 — End-to-end smoke test"

  DASH_POD=$(oc get pods -n "$NS" -l app=kv-codec-dashboard-v2 \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")

  if [[ -z "$DASH_POD" ]]; then
    warn "Dashboard pod not found — skipping smoke test"
    return
  fi

  echo "  Pod: $DASH_POD"
  echo ""

  # Test T4 vLLM health
  echo "  → T4 vLLM (prefill)..."
  T4_STATUS=$(oc exec -n "$NS" "$DASH_POD" -- \
    python3 -c "import urllib.request,json; r=urllib.request.urlopen('http://vllm-prefill-t4:8000/health',timeout=5); print('OK' if r.status==200 else 'FAIL')" \
    2>/dev/null || echo "ERROR")
  [[ "$T4_STATUS" == "OK" ]] && ok "T4 vLLM: healthy" || warn "T4 vLLM: $T4_STATUS"

  # Test L4 vLLM health
  echo "  → L4 vLLM (decode)..."
  L4_STATUS=$(oc exec -n "$NS" "$DASH_POD" -- \
    python3 -c "import urllib.request,json; r=urllib.request.urlopen('http://vllm-decode-l4:8000/health',timeout=5); print('OK' if r.status==200 else 'FAIL')" \
    2>/dev/null || echo "ERROR")
  [[ "$L4_STATUS" == "OK" ]] && ok "L4 vLLM: healthy" || warn "L4 vLLM: $L4_STATUS"

  # Test /api/status
  echo "  → Dashboard /api/status..."
  API_STATUS=$(oc exec -n "$NS" "$DASH_POD" -- \
    python3 -c "
import urllib.request,json
r=urllib.request.urlopen('http://localhost:5000/api/status',timeout=5)
d=json.loads(r.read())
print(f\"t4={d.get('t4_healthy')}, l4={d.get('l4_healthy')}, engine={d.get('codec_engine')}, go_up={d.get('go_codec_up')}\")
" 2>/dev/null || echo "ERROR")
  echo "  /api/status → $API_STATUS"

  # Test tiny P/D request
  echo "  → Tiny P/D request (Hello → prefill → codec → decode)..."
  PD_RESULT=$(oc exec -n "$NS" "$DASH_POD" -- \
    python3 -c "
import urllib.request,json,time
req = urllib.request.Request(
  'http://localhost:5000/api/request',
  data=json.dumps({'prompt':'Hello','max_tokens':3,'mode':'pd'}).encode(),
  headers={'Content-Type':'application/json'},
  method='POST'
)
t0=time.time()
r=urllib.request.urlopen(req,timeout=30)
d=json.loads(r.read())
elapsed=time.time()-t0
print(f\"ok={d.get('success')}, prefill={d.get('prefill_ms',0):.0f}ms, codec={d.get('codec_ms',0):.1f}ms, decode={d.get('decode_ms',0):.0f}ms, total={elapsed*1000:.0f}ms\")
" 2>/dev/null || echo "ERROR (vLLM may still be loading model)")
  echo "  P/D request → $PD_RESULT"

  ok "Step 5 — Smoke test complete"
}

# ── Main sequence ─────────────────────────────────────────────────────────────
banner "KV-Codec Cluster Rebuild"
echo "  Cluster : $CLUSTER_API"
echo "  Namespace: $NS"
echo "  Start from step: $START_FROM"
echo "  Skip GPU Operator: $SKIP_GPU"

run_step 1 step1_gpu
run_step 2 step2_vllm
run_step 3 step3_dashboard
run_step 4 step4_codec
run_step 4 step4b_route     # 4b always runs with step 4
run_step 5 step5_smoke

# ── Final summary ─────────────────────────────────────────────────────────────
banner "Rebuild Complete"

DASH_URL=$(oc get route kv-codec-dashboard-v2 -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
GO_URL=$(oc get route kv-codec-go-server      -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || echo "")

echo ""
echo -e "  ${BOLD}Dashboard  :${RESET} https://$DASH_URL"
echo -e "  ${BOLD}Go codec   :${RESET} https://$GO_URL"
echo ""
echo "  Quick verification commands:"
echo "    oc get pods -n $NS                                 # all pods running?"
echo "    oc logs -n $NS deploy/kv-codec-dashboard-v2 -f    # Python server logs"
echo "    oc logs -n $NS deploy/kv-codec-go-server -f       # Go codec logs"
echo ""
echo "  If vLLM is still loading the model, wait 5–10 min and refresh the dashboard."
echo "  T4/L4 status dots will turn green when both are ready."
echo ""
echo "  Day-2 (redeploy after code changes):"
echo "    ./rebuild_cluster.sh --update"
echo ""
echo "  Stuck? Run the repair script:"
echo "    bash debug_and_fix.sh"
echo ""
ok "Done!"
