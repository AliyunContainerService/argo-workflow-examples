#!/usr/bin/env bash
# Build the ConfigMap that holds evaluator.py + aggregator.py.
# Usage:
#   ./make-configmap.sh                 # write to ./scripts-configmap.yaml
#   ./make-configmap.sh apply            # also kubectl apply
set -euo pipefail
cd "$(dirname "$0")"

KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
NS="${NS:-default}"
NAME="embodied-eval-scripts"
OUT="scripts-configmap.yaml"

kubectl --kubeconfig="$KUBECONFIG" -n "$NS" create configmap "$NAME" \
  --from-file=evaluator.py=evaluator.py \
  --from-file=aggregator.py=aggregator.py \
  --dry-run=client -o yaml > "$OUT"

echo "Wrote $OUT"
if [[ "${1:-}" == "apply" ]]; then
  kubectl --kubeconfig="$KUBECONFIG" -n "$NS" apply -f "$OUT"
  echo "Applied to namespace $NS"
fi
