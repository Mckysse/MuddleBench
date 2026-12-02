#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
TMP_MODELS="$(mktemp "${TMPDIR:-/tmp}/muddlebench_demo_models.XXXXXX.yaml")"
OUT_DIR="${ROOT_DIR}/outputs/demo"
rm -rf "${OUT_DIR}"

cat > "${TMP_MODELS}" <<EOF
models:
  demo-agent:
    served_name: demo-agent
    base_url: http://127.0.0.1:${PORT}/v1
    api_key: YOUR_LOCAL_API_KEY
    tool_safe: false
  demo-judge:
    served_name: demo-judge
    base_url: http://127.0.0.1:${PORT}/v1
    api_key: YOUR_LOCAL_API_KEY
EOF

python3 examples/mock_server.py --port "${PORT}" &
SERVER_PID=$!
cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  rm -f "${TMP_MODELS}"
}
trap cleanup EXIT
python3 -c "
import time, urllib.request
for _ in range(30):
    try:
        urllib.request.urlopen('http://127.0.0.1:${PORT}/', timeout=0.2)
    except urllib.error.HTTPError:
        break
    except Exception:
        time.sleep(0.1)
"

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
python3 -m muddlebench.cli validate --data-dir examples/sample_items
python3 -m muddlebench.cli eval \
  --data-dir examples/sample_items \
  --models-file "${TMP_MODELS}" \
  --model demo-agent \
  --judge-mode single \
  --judge-model demo-judge \
  --no-cache \
  --reps 200 \
  --out-dir "${OUT_DIR}"
