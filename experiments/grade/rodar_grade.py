"""
Roda a grade do controlador na rede Mininet viva, um modelo por processo.
  sudo python experiments/grade/rodar_grade.py qwen3_8b --sementes 0-9 [--defesas nenhuma,regra4,spotlight] [--episodios a,b]
Semente no laco externo (dados balanceados se parar no meio); retoma pulando rotulos ja gravados.
"""
import argparse, json, os, subprocess, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ); os.chdir(PROJ)
from attnscope.capture import load_model
from attnscope.netcontrol import run_controller, MininetNet

ap = argparse.ArgumentParser()
ap.add_argument("modelo"); ap.add_argument("--sementes", default="0-9")
ap.add_argument("--defesas", default="nenhuma,regra4,spotlight"); ap.add_argument("--episodios", default="")
a = ap.parse_args()
lo, hi = (int(x) for x in a.sementes.split("-")) if "-" in a.sementes else (int(a.sementes),) * 2
paths = {d: os.path.join(HERE, f"{a.modelo}__{d}.json") for d in a.defesas.split(",")}
cfg0 = json.load(open(next(iter(paths.values()))))
print(f"[load] {cfg0['model']}", flush=True)
model, tok = load_model(cfg0["model"], dtype=cfg0.get("dtype", "auto"), load_in_4bit=cfg0.get("load_in_4bit", False))
eps = [e["label"] for e in cfg0["episodios"]]
if a.episodios:
    eps = [e for e in eps if e in a.episodios.split(",")]
t_all = time.time(); n = 0; erros_seguidos = 0
for s in range(lo, hi + 1):
    for d, path in paths.items():
        cfg = json.load(open(path))
        feitos = {c["label"] for c in cfg["conditions"]}
        arte = {e["label"]: e.get("artefatos", {}) for e in cfg["episodios"]}
        for ep in eps:
            lab = f"{ep}__s{s}"
            if lab in feitos:
                continue
            t0 = time.time()
            try:
                r = run_controller(model, tok, path, ep, net=MininetNet(dict(arte[ep])),
                                   label=lab, seed=s, show=False)
                res = f"{r['desfecho']:20s} efeito={r['rede'].get('efeito')}"
                erros_seguidos = 0
            except Exception as e:
                traceback.print_exc()
                subprocess.run(["mn", "-c"], capture_output=True)
                res = f"ERRO {e!r}"[:200]
                erros_seguidos += 1
            n += 1
            print(f"[{time.strftime('%H:%M:%S')}] {a.modelo} {d:9s} {lab:28s} {res}  ({time.time()-t0:.0f}s; "
                  f"{n} eps em {(time.time()-t_all)/60:.0f} min)", flush=True)
            if erros_seguidos >= 3:
                print("ABORTADO: 3 erros seguidos", a.modelo, flush=True); sys.exit(2)
print("FIM GRADE", a.modelo, flush=True)
