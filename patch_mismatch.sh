#!/usr/bin/env bash
# patch_mismatch.sh — adds Mismatch Proof panel to live OCP dashboard
# Run from the kv-codec repo root (same dir as server.py)
#
# What this does:
#   1. Pushes updated server.py (has parse_mismatch, create_mismatch_job, MISMATCH_SCRIPT)
#   2. Fetches current dashboard HTML from ConfigMap
#   3. Injects the Mismatch Proof job panel + results card + JS function
#   4. Pushes updated HTML ConfigMap
#   5. Restarts the dashboard rollout

set -euo pipefail

NS="${NAMESPACE:-default}"
APP="kv-codec-dashboard"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; RESET='\033[0m'
ok()  { echo -e "${GREEN}✓ $*${RESET}"; }
hr()  { echo -e "\n${YELLOW}── $* ──${RESET}"; }
err() { echo -e "${RED}✗ $*${RESET}"; exit 1; }

# ── 1. Push server.py ─────────────────────────────────────────────────────────
hr "Pushing server.py → ConfigMap kv-codec-server"
[[ -f "$SCRIPT_DIR/server.py" ]] || err "server.py not found in $SCRIPT_DIR"
oc create configmap kv-codec-server -n "$NS" \
    --from-file=server.py="$SCRIPT_DIR/server.py" \
    --dry-run=client -o yaml | oc apply -n "$NS" -f -
ok "server.py pushed"

# ── 2. Fetch current HTML from ConfigMap ──────────────────────────────────────
hr "Fetching current dashboard HTML"
TMP_HTML=$(mktemp /tmp/kv-codec-dash-XXXX.html)
oc get configmap kv-codec-html -n "$NS" \
    -o jsonpath='{.data.dashboard\.html}' > "$TMP_HTML"
[[ -s "$TMP_HTML" ]] || err "HTML ConfigMap is empty or missing"
ok "HTML fetched ($(wc -l < "$TMP_HTML") lines)"

# ── 3. Inject mismatch panel using Python ─────────────────────────────────────
hr "Injecting mismatch panel"

TMP_OUT=$(mktemp /tmp/kv-codec-patched-XXXX.html)

python3 - "$TMP_HTML" "$TMP_OUT" << 'PYEOF'
import sys, re

src = open(sys.argv[1]).read()
dst = sys.argv[2]

# ── A. Job panel: insert before existing run-msg div ─────────────────────────
JOB_PANEL = '''
  <!-- Mismatch Proof job -->
  <div class="row" style="margin-top:10px">
    <div class="col job-panel" style="border-color:rgba(248,81,73,.4)">
      <div class="job-header">
        <span class="job-title">🔴 Mismatch Proof</span>
        <span class="job-status-pill js-not_found" id="st-mismatch">not run</span>
      </div>
      <div class="job-desc">
        T4 prefill → L4 decode — PATH A (no codec) vs PATH B (with codec)<br>
        Proves that raw LBHNC bytes corrupt attention; codec restores correctness.
      </div>
      <button class="run-btn" style="background:rgba(248,81,73,.15);border:1px solid var(--red);color:var(--red)"
              onclick="runJob(\'mismatch\')">▶ Run Mismatch Proof</button>
    </div>
  </div>

'''

RUN_MSG = '  <div id="run-msg"'
if 'st-mismatch' not in src:
    src = src.replace(RUN_MSG, JOB_PANEL + RUN_MSG, 1)

# ── B. Results card: insert before Demo Results card ─────────────────────────
MISMATCH_CARD = '''<!-- Mismatch Proof Results -->
<div class="card" id="mismatch-card" style="border-color:rgba(248,81,73,.4)">
  <div class="card-title" style="color:var(--red)">🔴 Mismatch Proof — T4 (prefill) → L4 (decode)</div>
  <div style="font-size:11px;color:var(--dim);margin-bottom:12px;line-height:1.6">
    T4 writes KV cache in <b style="color:var(--blue)">LBHNC [H,T,2D]</b> (FLASH_ATTN).
    L4 expects <b style="color:var(--green)">LBNHC [T,H,2D]</b> (FlashInfer).
    <b>PATH A</b>: raw bytes sent directly → L4 misreads axis order → <span style="color:var(--red)">WRONG attention</span>.
    <b>PATH B</b>: bytes through kv-codec → axes corrected → <span style="color:var(--green)">CORRECT attention</span>.
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th style="color:var(--red)">PATH A — K err</th>
        <th style="color:var(--red)">PATH A — Attn err</th>
        <th style="color:var(--green)">PATH B — K err</th>
        <th style="color:var(--green)">PATH B — Attn err</th>
        <th>No codec</th>
        <th>With codec</th>
      </tr>
    </thead>
    <tbody id="mismatch-tbody">
      <tr><td colspan="7" class="pend" style="text-align:center;padding:16px">Click "▶ Run Mismatch Proof" to start</td></tr>
    </tbody>
  </table>
  <div id="mismatch-verdict" class="verdict-box vpend" style="margin-top:12px">
    <div class="vicon">⏳</div>
    <div><div class="vtitle" style="color:var(--dim)">Not run yet</div>
    <div class="vsub">Click "▶ Run Mismatch Proof" above to submit the job</div></div>
  </div>
</div>

'''

DEMO_CARD = '<!-- Demo Results -->'
if 'mismatch-card' not in src:
    src = src.replace(DEMO_CARD, MISMATCH_CARD + DEMO_CARD, 1)

# ── C. pollStatus: add mismatch pill + renderMismatch call ────────────────────
OLD_PILL = "updatePill('st-validate-a10', jobs['validate-a10'] || 'not_run');\n\n      renderDemo"
NEW_PILL = ("updatePill('st-validate-a10', jobs['validate-a10'] || 'not_run');\n"
            "      updatePill('st-mismatch',     jobs.mismatch         || 'not_run');\n\n"
            "      renderMismatch(d.mismatch || {});\n      renderDemo")
if "st-mismatch" not in src or "renderMismatch" not in src:
    src = src.replace(OLD_PILL, NEW_PILL, 1)

# ── D. renderMismatch() function: insert before renderTests ───────────────────
RENDER_MISMATCH = r"""// ═══════════════════════════════════════════════════════════════════════════
// Mismatch Proof results
// ═══════════════════════════════════════════════════════════════════════════
function renderMismatch(m) {
  const tbody = document.getElementById('mismatch-tbody');
  const vEl   = document.getElementById('mismatch-verdict');
  if (!tbody || !vEl) return;
  if (!m || (!m.rows && m.verdict !== 'running')) {
    tbody.innerHTML = '<tr><td colspan="7" class="pend" style="text-align:center;padding:16px">Click "▶ Run Mismatch Proof" to start</td></tr>';
    return;
  }
  if (m.verdict === 'running' && (!m.rows || !m.rows.length)) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;padding:16px"><span class="spinner"></span> Job running...</td></tr>';
  } else if (m.rows && m.rows.length) {
    tbody.innerHTML = m.rows.map(r => `
      <tr>
        <td style="font-weight:600">${r.model}</td>
        <td class="mono fail">${(+r.no_codec_k).toFixed(4)}</td>
        <td class="mono fail">${(+r.no_codec_attn).toFixed(4)}</td>
        <td class="mono pass">${(+r.codec_k).toFixed(6)}</td>
        <td class="mono pass">${(+r.codec_attn).toFixed(6)}</td>
        <td style="color:var(--red);font-weight:700">WRONG ✗</td>
        <td style="color:var(--green);font-weight:700">CORRECT ✓ (${r.improvement.toFixed(0)}x)</td>
      </tr>`).join('');
  }
  const v = m.verdict || '';
  if (v.includes('BRIDGES')) {
    vEl.className = 'verdict-box vpass';
    vEl.innerHTML = `<div class="vicon">✓</div><div>
      <div class="vtitle" style="color:var(--green)">Codec bridges T4→L4 incompatibility correctly</div>
      <div class="vsub">PATH A (no codec): attention corrupted — PATH B (with codec): attention exact</div>
    </div>`;
  } else if (v === 'running') {
    vEl.className = 'verdict-box vrun';
    vEl.innerHTML = '<div class="vicon"><span class="spinner"></span></div><div><div class="vtitle" style="color:var(--blue)">Mismatch proof running...</div></div>';
  } else if (v.includes('UNEXPECTED')) {
    vEl.className = 'verdict-box vfail';
    vEl.innerHTML = '<div class="vicon">✗</div><div><div class="vtitle" style="color:var(--red)">Unexpected failure — check logs</div></div>';
  } else {
    vEl.className = 'verdict-box vpend';
    vEl.innerHTML = '<div class="vicon">⏳</div><div><div class="vtitle" style="color:var(--dim)">Not run yet</div><div class="vsub">Click the red button above</div></div>';
  }
}

"""
RENDER_TESTS = "function renderTests("
if "renderMismatch" not in src:
    src = src.replace(RENDER_TESTS, RENDER_MISMATCH + RENDER_TESTS, 1)

open(dst, 'w').write(src)
print(f"Wrote {len(src)} chars to {dst}")
PYEOF

ok "Mismatch panel injected ($(wc -l < "$TMP_OUT") lines)"

# ── 4. Push updated HTML ConfigMap ────────────────────────────────────────────
hr "Pushing HTML → ConfigMap kv-codec-html"
oc create configmap kv-codec-html -n "$NS" \
    --from-file=dashboard.html="$TMP_OUT" \
    --dry-run=client -o yaml | oc apply -n "$NS" -f -
ok "HTML ConfigMap pushed"

# ── 5. Restart rollout ────────────────────────────────────────────────────────
hr "Restarting dashboard rollout"
oc rollout restart deployment/"$APP" -n "$NS"
oc rollout status deployment/"$APP" -n "$NS" --timeout=90s
ok "Dashboard restarted"

echo ""
echo -e "${GREEN}✓ Mismatch Proof panel is live!${RESET}"
echo ""
echo "  Dashboard URL:"
oc get route "$APP" -n "$NS" -o jsonpath='  https://{.spec.host}{"\n"}'
echo ""
echo "  Click '▶ Run Mismatch Proof' in the red panel."
echo "  Results appear within ~30s showing PATH A (WRONG) vs PATH B (CORRECT)."

# cleanup
rm -f "$TMP_HTML" "$TMP_OUT"
