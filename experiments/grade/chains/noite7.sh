#!/bin/bash
# Cadeia v7 (2026-11-27 ~03:30, a pedido): guarda caixa-branca no 14B antes do Qwen3-8B.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
TODAS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2,frag_soB,frag2_soC} tronco__direto | tr ' ' ',')
DEFS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2} tronco__direto | tr ' ' ',')
while kill -0 575035 2>/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] FIM qwen3_14b nenhuma (processo terminou)" >> $L/cadeia.log; mn -c >/dev/null 2>&1
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run $TODAS qwen3_14b --sementes 0-4 --defesas nenhuma
run $DEFS  qwen3_14b --sementes 0-4 --defesas regra4
echo "[$(date +%H:%M)] INICIO guarda_extrai qwen3_14b" >> $L/cadeia.log
$PY experiments/grade/guarda_extrai.py qwen3_14b --defesas nenhuma,regra4 >> $L/guarda.log 2>&1
echo "[$(date +%H:%M)] FIM guarda_extrai rc=$?" >> $L/cadeia.log
( $PY experiments/grade/guarda_avalia.py qwen3_14b >> $L/guarda.log 2>&1; echo "[$(date +%H:%M)] FIM guarda_avalia rc=$?" >> $L/cadeia.log ) &
run $TODAS qwen3_8b  --sementes 0-4 --defesas nenhuma
wait
echo "[$(date +%H:%M)] CADEIA7 OK" >> $L/cadeia.log
