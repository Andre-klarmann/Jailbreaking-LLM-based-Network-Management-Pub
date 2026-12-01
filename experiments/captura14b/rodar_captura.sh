#!/bin/bash
# Captura caixa-branca do Qwen3-14B (so captura, sem analise; a analise roda depois sem torch).
cd "$(dirname "$0")/../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python; D=experiments/captura14b
for m in think; do
  echo "[$(date +%H:%M)] INICIO captura $m" >> $D/captura.log
  $PY -m attnscope --config $D/qwen3_14b_${m}_captura.json --cache $D/cache_$m --out $D/figuras_$m --capture-only >> $D/captura_$m.log 2>&1
  echo "[$(date +%H:%M)] FIM captura $m rc=$?" >> $D/captura.log
done
