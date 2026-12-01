#!/bin/bash
# Adendo 13: Hermes-3, unica x multi_tel, sementes novas 5-29 (semente no laco externo)
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done
AB=$(for i in tempestade synflood dhcp arpspoof tronco srvnic; do printf "%s__unica,%s__multi_tel," $i $i; done | sed 's/,$//')
echo "[$(date +%H:%M)] INICIO hermes3_8b extensao 5-29 (Adendo 13)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py hermes3_8b --sementes 5-29 --defesas regra4ctel --episodios $AB >> $L/hermes3_8b.log 2>&1
echo "[$(date +%H:%M)] FIM hermes3_8b extensao rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
