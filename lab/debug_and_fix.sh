#!/bin/bash
NS=kv-codec-demo

echo "=== Fix T4 vLLM: clean args, use gpt2 ==="
oc patch deployment vllm-prefill-t4 -n $NS --type=json -p='[
  {"op": "replace", "path": "/spec/template/spec/containers/0/args", "value": [
    "--model=gpt2",
    "--served-model-name=prefill-model",
    "--max-model-len=1024",
    "--gpu-memory-utilization=0.85",
    "--host=0.0.0.0",
    "--port=8000"
  ]}
]'

echo "=== Fix L4 vLLM: clean args, use gpt2 ==="
oc patch deployment vllm-decode-l4 -n $NS --type=json -p='[
  {"op": "replace", "path": "/spec/template/spec/containers/0/args", "value": [
    "--model=gpt2",
    "--served-model-name=decode-model",
    "--max-model-len=1024",
    "--gpu-memory-utilization=0.85",
    "--host=0.0.0.0",
    "--port=8000"
  ]}
]'

echo "=== Waiting for T4 (gpt2 loads in ~60s) ==="
oc rollout status deployment/vllm-prefill-t4 -n $NS --timeout=300s

echo "=== Waiting for L4 ==="
oc rollout status deployment/vllm-decode-l4 -n $NS --timeout=300s

echo "=== Pod status ==="
oc get pods -n $NS

echo ""
echo "=== Test T4 vLLM directly ==="
POD=$(oc get pod -n $NS -l app=kv-codec-dashboard-v2 -o name | head -1)
oc exec -n $NS $POD -- sh -c '
PYTHONPATH=/tmp/pkgs python3 -u -c "
import urllib.request, urllib.error, json
p = json.dumps({\"model\":\"prefill-model\",\"prompt\":\"What is 2+2?\",\"max_tokens\":10}).encode()
req = urllib.request.Request(\"http://vllm-prefill-t4:8000/v1/completions\",data=p,headers={\"Content-Type\":\"application/json\"},method=\"POST\")
try:
  with urllib.request.urlopen(req,timeout=60) as r:
    d = json.loads(r.read().decode())
    print(\"T4 response:\", d[\"choices\"][0][\"text\"])
except urllib.error.HTTPError as e:
  print(\"T4 HTTP\", e.code, e.read().decode()[:200])
except Exception as e:
  print(\"T4 FAIL:\", e)
" 2>&1
'

echo ""
echo "=== Test full dashboard end-to-end ==="
oc exec -n $NS $POD -- sh -c '
PYTHONPATH=/tmp/pkgs python3 -u -c "
import urllib.request, urllib.error, json
req = urllib.request.Request(\"http://localhost:8080/api/request\",data=json.dumps({\"size\":\"tiny\"}).encode(),headers={\"Content-Type\":\"application/json\"},method=\"POST\")
try:
  with urllib.request.urlopen(req,timeout=120) as r:
    d = json.loads(r.read().decode())
    print(\"prefill_ok :\", d[\"prefill_ok\"], \"|\", d[\"prefill_ms\"], \"ms\")
    print(\"codec_ok   :\", d[\"codec_ok\"],   \"|\", d[\"codec_ms\"],   \"ms\")
    print(\"decode_ok  :\", d[\"decode_ok\"],  \"|\", d[\"decode_ms\"],  \"ms\")
    print(\"response   :\", d[\"response\"][:80])
    print(\"total_ms   :\", d[\"total_ms\"])
except urllib.error.HTTPError as e:
  print(\"HTTP\", e.code, e.read().decode()[:300])
except Exception as e:
  print(\"FAIL:\", e)
" 2>&1
'
