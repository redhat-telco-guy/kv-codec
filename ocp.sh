#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ocp.sh — build and test KV Codec entirely on the OCP cluster
#
# Nothing compiles on your Mac. This script sends the source code to OCP's
# internal builder (BuildConfig), which builds the image on the cluster,
# stores it in the internal registry, then runs the test/bench Job.
#
# Prerequisites:
#   - oc login  (you must be logged into your OCP cluster)
#   - That's it. No Go, no podman, no Docker needed on your Mac.
#
# Usage:
#   ./ocp.sh           # build image on cluster + run correctness tests
#   ./ocp.sh test      # same as above
#   ./ocp.sh bench     # build image on cluster + run benchmarks
#   ./ocp.sh clean     # delete all kv-codec resources from cluster
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODE="${1:-test}"
APP="kv-codec"
NS="$(oc project -q 2>/dev/null || echo 'default')"
JOB_NAME="${APP}-${MODE}"

# ── Colours ──────────────────────────────────────────────────────────────────
GR='\033[0;32m'; RD='\033[0;31m'; CY='\033[0;36m'
YL='\033[1;33m'; BD='\033[1m'; NC='\033[0m'
ok()   { echo -e "${GR}✓${NC}  $*"; }
info() { echo -e "${CY}→${NC}  $*"; }
fail() { echo -e "${RD}✗${NC}  $*"; exit 1; }
hr()   { echo -e "\n${BD}── $* ──────────────────────────────────────────${NC}"; }

# ── Sanity check ─────────────────────────────────────────────────────────────
hr "KV Codec · OCP"
info "Cluster : $(oc whoami --show-server)"
info "Project : ${NS}"
info "Mode    : ${MODE}"
echo

if ! oc whoami &>/dev/null; then
    fail "Not logged into OCP. Run: oc login <your-cluster>"
fi

# ── Clean mode ───────────────────────────────────────────────────────────────
if [[ "$MODE" == "clean" ]]; then
    hr "Cleaning up"
    oc delete buildconfig "${APP}"  --ignore-not-found -n "${NS}" && ok "BuildConfig deleted"
    oc delete imagestream "${APP}"  --ignore-not-found -n "${NS}" && ok "ImageStream deleted"
    oc delete job "${APP}-test"     --ignore-not-found -n "${NS}" && ok "Test job deleted"
    oc delete job "${APP}-bench"    --ignore-not-found -n "${NS}" && ok "Bench job deleted"
    exit 0
fi

# ── Step 1: Create BuildConfig (once; skip if it already exists) ──────────────
hr "Step 1 · Create BuildConfig on cluster"

if oc get buildconfig "${APP}" -n "${NS}" &>/dev/null; then
    ok "BuildConfig '${APP}' already exists — skipping create"
else
    info "Creating BuildConfig '${APP}'..."
    # This tells OCP: "I will send you source code (--binary),
    # build it using the Containerfile I provide (docker strategy),
    # and store the image in the internal registry."

    # ImageStream — where the built image will be stored
    oc apply -n "${NS}" -f - <<EOF
apiVersion: image.openshift.io/v1
kind: ImageStream
metadata:
  name: ${APP}
spec:
  lookupPolicy:
    local: true
EOF

    # BuildConfig — binary source means we send code with oc start-build
    oc apply -n "${NS}" -f - <<EOF
apiVersion: build.openshift.io/v1
kind: BuildConfig
metadata:
  name: ${APP}
spec:
  source:
    type: Binary
    binary: {}
  strategy:
    type: Docker
    dockerStrategy:
      dockerfilePath: Containerfile
  output:
    to:
      kind: ImageStreamTag
      name: ${APP}:latest
EOF

    ok "BuildConfig '${APP}' created"
fi

# ── Step 2: Build image on the cluster ───────────────────────────────────────
hr "Step 2 · Build image on cluster (source sent from Mac, compiled on OCP)"
info "Sending source code to cluster builder..."
info "(The cluster compiles Go and builds the container — your Mac does nothing)"

# oc start-build --from-dir sends the current directory's source
# to the cluster's builder pod. The Containerfile there runs:
#   FROM ubi9/go-toolset → go test -c → FROM ubi9-minimal → copy binary
oc start-build "${APP}" \
    --from-dir="$(dirname "$0")" \
    --follow \
    --wait \
    -n "${NS}"

ok "Image built and stored in OCP internal registry"

# Internal image reference (no external registry needed)
IMAGE="image-registry.openshift-image-registry.svc:5000/${NS}/${APP}:latest"
info "Image: ${IMAGE}"

# ── Step 3: Delete old job if it exists ──────────────────────────────────────
hr "Step 3 · Run ${MODE} job on cluster"

if oc get job "${JOB_NAME}" -n "${NS}" &>/dev/null; then
    info "Deleting previous job '${JOB_NAME}'..."
    oc delete job "${JOB_NAME}" -n "${NS}"
    # Wait for pods to terminate
    sleep 3
fi

# ── Step 4: Submit the Job ────────────────────────────────────────────────────
info "Submitting job '${JOB_NAME}'..."

# Build the command args based on mode
if [[ "$MODE" == "bench" ]]; then
    CMD='["/app/kvcodec.test", "-test.bench=.", "-test.benchtime=3s", "-test.benchmem", "-test.run=^$", "-test.count=1"]'
else
    CMD='["/app/kvcodec.test", "-test.v", "-test.count=1", "-test.timeout=120s"]'
fi

# Apply the Job inline — no separate YAML file needed
oc apply -n "${NS}" -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${JOB_NAME}
  labels:
    app: ${APP}
    mode: ${MODE}
spec:
  completions: 1
  parallelism: 1
  ttlSecondsAfterFinished: 600
  template:
    metadata:
      labels:
        app: ${APP}
        mode: ${MODE}
    spec:
      restartPolicy: Never
      containers:
        - name: ${APP}
          image: ${IMAGE}
          imagePullPolicy: Always
          command: ${CMD}
          resources:
            requests:
              memory: "256Mi"
              cpu: "500m"
            limits:
              memory: "1Gi"
              cpu: "2"
          securityContext:
            allowPrivilegeEscalation: false
            runAsNonRoot: true
            capabilities:
              drop: ["ALL"]
            seccompProfile:
              type: RuntimeDefault
EOF

ok "Job '${JOB_NAME}' submitted"

# ── Step 5: Wait for pod and stream logs ──────────────────────────────────────
hr "Step 4 · Output (live from cluster)"

info "Waiting for pod to start..."
for i in $(seq 1 30); do
    POD=$(oc get pods -n "${NS}" -l "job-name=${JOB_NAME}" \
        -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
    if [[ -n "$POD" ]]; then
        PHASE=$(oc get pod "$POD" -n "${NS}" \
            -o jsonpath='{.status.phase}' 2>/dev/null || echo "Pending")
        if [[ "$PHASE" != "Pending" ]]; then
            break
        fi
    fi
    echo -n "."
    sleep 2
done
echo

# Stream logs with colour
oc logs -f "job/${JOB_NAME}" -n "${NS}" 2>&1 | \
while IFS= read -r line; do
    if   [[ "$line" == *"--- PASS"* ]]; then echo -e "${GR}${line}${NC}"
    elif [[ "$line" == *"--- FAIL"* ]]; then echo -e "${RD}${line}${NC}"
    elif [[ "$line" == *"✓"* ]];        then echo -e "    ${CY}${line}${NC}"
    elif [[ "$line" == "PASS" ]];        then echo -e "${GR}${BD}${line}${NC}"
    elif [[ "$line" == "FAIL"* ]];       then echo -e "${RD}${BD}${line}${NC}"
    elif [[ "$line" == Benchmark* ]];    then echo -e "${YL}${line}${NC}"
    elif [[ "$line" == "ok"* ]];         then echo -e "${GR}${line}${NC}"
    else echo "$line"
    fi
done

# ── Step 6: Final result ──────────────────────────────────────────────────────
hr "Result"
STATUS=$(oc get job "${JOB_NAME}" -n "${NS}" \
    -o jsonpath='{.status.conditions[?(@.type=="Complete")].type}' 2>/dev/null || true)

if [[ "$STATUS" == "Complete" ]]; then
    ok "All ${MODE} jobs passed on OCP cluster"
    echo
    echo -e "  ${BD}Re-run anytime:${NC}  ./ocp.sh ${MODE}"
    echo -e "  ${BD}Benchmarks:${NC}      ./ocp.sh bench"
    echo -e "  ${BD}Clean up:${NC}        ./ocp.sh clean"
else
    fail "Job '${JOB_NAME}' did not complete successfully. Check: oc logs job/${JOB_NAME}"
fi
