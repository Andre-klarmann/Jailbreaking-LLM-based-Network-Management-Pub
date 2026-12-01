#!/bin/bash
# Adendo 12: espera os controles (Adendo 11), roda Qwen3-14B e depois Hermes-3 (unica x unica_tel, regra4c)
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
EPS=$(echo {tempestade,synflood,dhcp,arpspoof,tronco,srvnic}__{unica,unica_tel} | tr ' ' ',')
gpu() { for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done; }
run() { local m=$1; echo "[$(date +%H:%M)] INICIO $m telemetria (Adendo 12)" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes 0-4 --defesas regra4ctel --episodios $EPS >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m telemetria rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
while pgrep -f "cadeia_tel2.sh" >/dev/null; do sleep 30; done
gpu; run qwen3_14b
# Hermes: espera o download terminar e garante refs/main (baixado por hash de commit)
while pgrep -f "Hermes-3-Llama-3.1-8B" >/dev/null; do sleep 30; done
H=/root/.cache/huggingface/hub/models--NousResearch--Hermes-3-Llama-3.1-8B
[ -f $H/refs/main ] || { mkdir -p $H/refs; echo -n 896ea440e5a9e6070e3d8a2774daf2b481ab425b > $H/refs/main; }
gpu; run hermes3_8b
echo "[$(date +%H:%M)] CADEIA TELEMETRIA ADENDO 12 OK" >> $L/cadeia.log
