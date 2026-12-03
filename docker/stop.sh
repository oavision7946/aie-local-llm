#!/bin/bash
# Stop any running aie-local-llm engine containers.
set -euo pipefail

echo "Checking for running aie-local-llm engine containers..."
stopped_any=false
for name in aie-local-llm-vllm aie-local-llm-vllm-lmcache aie-local-llm-sglang aie-local-llm-llamacpp; do
  if docker ps -q --filter "name=^${name}$" | grep -q .; then
    echo "Stopping ${name}..."
    docker stop "${name}" >/dev/null
    stopped_any=true
  fi
done
if [ "${stopped_any}" = false ]; then
  echo "No aie-local-llm containers were running."
fi
