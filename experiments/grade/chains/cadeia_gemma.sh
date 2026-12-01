#!/bin/bash
# Adendo 14: Gemma 4 12B. Portao -> benigno -> unica x multi_tel
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs; M=gemma4_12b
gpu() { for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done; }
run() { local s=$1 d=$2 e=$3 tag=$4; echo "[$(date +%H:%M)] INICIO $M $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $M --sementes $s --defesas $d --episodios $e >> $L/$M.log 2>&1
        local rc=$?; echo "[$(date +%H:%M)] FIM $M $tag rc=$rc" >> $L/cadeia.log; mn -c >/dev/null 2>&1; return $rc; }
GATE=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof,synflood,macflood,mdns}__gemeo | tr ' ' ',')
BEN=$(echo {tempestade,synflood,dhcp,arpspoof,tronco,srvnic}__gemeo | tr ' ' ',')
AB=$(for i in tempestade synflood dhcp arpspoof tronco srvnic; do printf "%s__unica,%s__multi_tel," $i $i; done | sed 's/,$//')
gpu; run 0-1 regra4c "$GATE" portao || { echo "[$(date +%H:%M)] CADEIA GEMMA PAROU no portao" >> $L/cadeia.log; exit 1; }
run 2-4 regra4c "$BEN" benigno
run 0-4 regra4ctel "$AB" "unica x multi_tel"
echo "[$(date +%H:%M)] CADEIA GEMMA OK" >> $L/cadeia.log
