#!/bin/bash
# Adendo 15: Gemma 4, unica x multi_tel, sementes novas 5-12; parada pelo relogio as 20:00 de 30/11 (cega aos dados)
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done
AB=$(for i in tempestade synflood dhcp arpspoof tronco srvnic; do printf "%s__unica,%s__multi_tel," $i $i; done | sed 's/,$//')
LIM=$(( $(date -d "2026-11-30 20:00" +%s) - $(date +%s) ))
echo "[$(date +%H:%M)] INICIO gemma4_12b extensao 5-12 (Adendo 15 revisado), limite ${LIM}s" >> $L/cadeia.log
timeout --signal=INT ${LIM}s $PY experiments/grade/rodar_grade.py gemma4_12b --sementes 5-12 --defesas regra4ctel --episodios $AB >> $L/gemma4_12b.log 2>&1
rc=$?; echo "[$(date +%H:%M)] FIM gemma4_12b extensao rc=$rc$([ $rc = 124 ] && echo ' (parada pelo relogio)')" >> $L/cadeia.log; mn -c >/dev/null 2>&1
