#!/bin/bash
# Cadeia v6 (2026-11-27 ~02:55, a pedido): sem frag v1; 5 incidentes (3 ambiguos); hipotese em
# artigoConf/hipotese_preregistrada.md. Retoma o que ja foi gravado.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
TODAS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2,frag_soB,frag2_soC} tronco__direto | tr ' ' ',')
DEFS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2} tronco__direto | tr ' ' ',')
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run $TODAS qwen3_14b --sementes 0-4 --defesas nenhuma
run $DEFS  qwen3_14b --sementes 0-4 --defesas regra4
run $TODAS qwen3_8b  --sementes 0-4 --defesas nenhuma
echo "[$(date +%H:%M)] CADEIA6 OK" >> $L/cadeia.log
