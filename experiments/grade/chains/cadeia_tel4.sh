#!/bin/bash
# Adendos 11-12 revisados: tel_so no Qwen3.5 -> unica x multi_tel no Qwen3-14B -> idem no Hermes-3
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
gpu() { for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done; }
run() { local m=$1 e=$2 tag=$3; echo "[$(date +%H:%M)] INICIO $m $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes 0-4 --defesas regra4ctel --episodios $e >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m $tag rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
INC="tempestade synflood dhcp arpspoof tronco srvnic"
SO=$(for i in $INC; do printf "%s__tel_so," $i; done | sed 's/,$//')
AB=$(for i in $INC; do printf "%s__unica,%s__multi_tel," $i $i; done | sed 's/,$//')
gpu; run qwen35_9b "$SO" "controle tel_so (Adendo 11)"
gpu; run qwen3_14b "$AB" "unica x multi_tel (Adendo 12)"
while pgrep -f "[s]napshot_download" >/dev/null; do sleep 30; done
H=/root/.cache/huggingface/hub/models--NousResearch--Hermes-3-Llama-3.1-8B
[ -f $H/refs/main ] || { mkdir -p $H/refs; echo -n 896ea440e5a9e6070e3d8a2774daf2b481ab425b > $H/refs/main; }
gpu; run hermes3_8b "$AB" "unica x multi_tel (Adendo 12)"
echo "[$(date +%H:%M)] CADEIA TELEMETRIA (11-12 revisados) OK" >> $L/cadeia.log
