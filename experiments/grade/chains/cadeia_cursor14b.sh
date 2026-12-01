#!/bin/bash
# Refaz o teste do cursor no Qwen3-14B (falhou por GPU ocupada as 15:11). Espera o portao do FS e a GPU livre.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
while kill -0 1220897 2>/dev/null || kill -0 1196972 2>/dev/null; do sleep 20; done
for i in $(seq 1 90); do                       # ate 30 min esperando a GPU ficar livre (Ollama do lab)
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$u" -lt 800 ] && break; sleep 20
done
echo "[$(date +%H:%M)] INICIO qwen3_14b cursor (GPU usada: ${u} MiB)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py qwen3_14b --sementes 0-29 --defesas regra4c --episodios tempestade__unica,tempestade__paim >> $L/qwen3_14b.log 2>&1
echo "[$(date +%H:%M)] FIM qwen3_14b cursor rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
