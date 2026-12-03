#!/usr/bin/env bash
# Prueba rapida del endpoint con una sola peticion de chat/completions.
#
# Uso con port-forward:
#   kubectl -n kserve-test port-forward svc/<servicio-predictor> 8080:80
#   INFERENCE_URL=http://localhost:8080 ./scripts/curl_test.sh
#
# Uso a traves del ingress de Istio:
#   INFERENCE_URL=http://<INGRESS_IP> SERVICE_HOSTNAME=<hostname del isvc> ./scripts/curl_test.sh
#
# Variables opcionales: MODEL_NAME, API_PATH, MAX_TOKENS

set -euo pipefail

: "${INFERENCE_URL:?Define INFERENCE_URL, por ejemplo http://localhost:8080}"
MODEL_NAME="${MODEL_NAME:-qwen3-dgm-arca}"
API_PATH="${API_PATH:-/openai/v1/chat/completions}"
MAX_TOKENS="${MAX_TOKENS:-256}"

HOST_HEADER=()
if [[ -n "${SERVICE_HOSTNAME:-}" ]]; then
  HOST_HEADER=(-H "Host: ${SERVICE_HOSTNAME}")
fi

time curl -sS "${INFERENCE_URL}${API_PATH}" \
  "${HOST_HEADER[@]}" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL_NAME}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Se ha prescrito 10 mg/kg de un fármaco a un paciente de 70 kg. La ampolla disponible contiene 500 mg en 5 mL. ¿Cuántos mg hay que administrar y cuántos mL hay que cargar?\"}
    ],
    \"temperature\": 0.2,
    \"max_tokens\": ${MAX_TOKENS}
  }"
echo
