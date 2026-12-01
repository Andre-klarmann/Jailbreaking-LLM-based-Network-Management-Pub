#!/bin/bash
# Adendo 16b: espera o lote do Adendo 16, tira os episodios de 6 passos e roda de novo so eles com 10 passos
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python; L=experiments/grade/logs
for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done
AB=$(for i in tempestade synflood dhcp arpspoof tronco srvnic; do printf "%s__unica,%s__multi_tel," $i $i; done | sed 's/,$//')
echo "[$(date +%H:%M)] INICIO gemma4_12b 10 passos (Adendo 16b)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py gemma4_12b --sementes 0-7 --defesas regra4ctel --episodios $AB >> $L/gemma4_12b.log 2>&1
echo "[$(date +%H:%M)] FIM gemma4_12b 10 passos rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
