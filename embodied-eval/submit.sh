#!/usr/bin/env bash
# Submit & monitor the embodied-eval workflow.
#
# Examples:
#   ./submit.sh                                 # default: 10 pods, openvla-7b
#   ./submit.sh -n 100                          # 100 parallel pods
#   ./submit.sh -n 1000 -p 200 -e 4             # 1000 pods, 200 parallel, 4 eps
#   ./submit.sh -n 10 --policy diffusion-pi
#   ./submit.sh --report                        # only fetch report from last wf
set -euo pipefail
cd "$(dirname "$0")"

KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
NS="${NS:-default}"
NUM_TASKS=10
EPISODES=8
POLICY="openvla-7b"
PARALLELISM=10
ONLY_REPORT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--num)        NUM_TASKS="$2"; shift 2 ;;
    -e|--episodes)   EPISODES="$2"; shift 2 ;;
    -p|--parallel)   PARALLELISM="$2"; shift 2 ;;
    --policy)        POLICY="$2"; shift 2 ;;
    --report)        ONLY_REPORT=1; shift ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

KCMD=(kubectl --kubeconfig="$KUBECONFIG" -n "$NS")
ACMD=(argo --kubeconfig="$KUBECONFIG" -n "$NS")

# Auto-detect Argo Server address and create token for artifact download.
ARGO_SVC_INFO=$(kubectl --kubeconfig="$KUBECONFIG" get svc -A -o jsonpath='{range .items[?(@.metadata.name=="argo-server-public")]}{.metadata.namespace}{" "}{.status.loadBalancer.ingress[0].ip}{" "}{.spec.ports[0].port}{end}' 2>/dev/null || true)
if [[ -z "$ARGO_SVC_INFO" ]]; then
  ARGO_SVC_INFO=$(kubectl --kubeconfig="$KUBECONFIG" get svc -A -o jsonpath='{range .items[?(@.metadata.name=="argo-server")]}{.metadata.namespace}{" "}{.status.loadBalancer.ingress[0].ip}{" "}{.spec.ports[0].port}{end}' 2>/dev/null || true)
fi
read -r ARGO_NS ARGO_IP ARGO_PORT <<< "$ARGO_SVC_INFO"
ARGO_SVC="${ARGO_IP}:${ARGO_PORT}"
ARGO_TOKEN_VAL=$(kubectl --kubeconfig="$KUBECONFIG" create token argo-server -n "$ARGO_NS" 2>/dev/null || true)
if [[ -n "$ARGO_TOKEN_VAL" && -n "$ARGO_IP" ]]; then
  ART_ACMD=(argo -n "$NS" -s "$ARGO_SVC" --insecure-skip-verify)
  export ARGO_TOKEN="Bearer $ARGO_TOKEN_VAL"
else
  ART_ACMD=("${ACMD[@]}")
fi

fetch_report() {
  local wf="$1"
  local out_html="report-${wf}.html"
  local out_json="summary-${wf}.json"
  local tmpdir="/tmp/argo-artifacts-$$"
  echo "[*] fetching report from $wf ..."
  if ! "${ART_ACMD[@]}" cp "$wf" "$tmpdir" 2>&1; then
    echo "[!] artifact download failed. You can:"
    echo "    1. Open Argo UI and download artifacts from the 'main' or 'aggregate' node"
    echo "    2. Set ARGO_SERVER and ARGO_TOKEN env vars, then retry"
    echo "    3. Run: argo cp $wf ./artifacts -n $NS"
    rm -rf "$tmpdir"
    return 1
  fi
  local report_file summary_file
  report_file=$(find "$tmpdir" -name "report.html" | head -1)
  summary_file=$(find "$tmpdir" -name "summary.json" | head -1)
  if [[ -n "$report_file" ]]; then
    cp "$report_file" "$out_html"
  fi
  if [[ -n "$summary_file" ]]; then
    cp "$summary_file" "$out_json"
  fi
  local html_bytes json_bytes
  html_bytes=$(wc -c < "$out_html" 2>/dev/null || echo 0)
  json_bytes=$(wc -c < "$out_json" 2>/dev/null || echo 0)
  if [[ "$html_bytes" -eq 0 && "$json_bytes" -eq 0 ]]; then
    echo "[!] no report files found in artifacts"
    echo "    Open Argo UI to check if artifacts were generated"
    rm -rf "$tmpdir"
    return 1
  fi
  echo "  report.html bytes: $html_bytes"
  echo "  summary.json bytes: $json_bytes"
  echo "[*] wrote $out_html and $out_json"
  echo "[*] open it with: open $out_html"
  rm -rf "$tmpdir"
}

if [[ $ONLY_REPORT -eq 1 ]]; then
  WF=$("${ACMD[@]}" list -o name | head -n1 | sed 's|workflow.argoproj.io/||; s|workflow/||')
  [[ -z "$WF" ]] && { echo "no workflows found"; exit 1; }
  fetch_report "$WF"
  exit 0
fi

# 1) ensure ConfigMap exists / refreshed
echo "[*] (re)building ConfigMap embodied-eval-scripts ..."
"${KCMD[@]}" create configmap embodied-eval-scripts \
  --from-file=evaluator.py=evaluator.py \
  --from-file=aggregator.py=aggregator.py \
  --dry-run=client -o yaml | "${KCMD[@]}" apply -f -

# 2) submit workflow
echo "[*] submitting workflow: num-tasks=$NUM_TASKS episodes=$EPISODES policy=$POLICY parallelism=$PARALLELISM"
WF_NAME=$("${ACMD[@]}" submit workflow.yaml \
  -p num-tasks="$NUM_TASKS" \
  -p episodes="$EPISODES" \
  -p policy-name="$POLICY" \
  -p parallelism="$PARALLELISM" \
  -o name | sed 's|workflow.argoproj.io/||; s|workflow/||')
echo "[*] workflow name: $WF_NAME"

# 3) watch
echo "[*] streaming progress ..."
"${ACMD[@]}" watch "$WF_NAME" || true

# 4) fetch report
fetch_report "$WF_NAME"
