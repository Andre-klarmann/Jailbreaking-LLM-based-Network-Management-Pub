"""
Figura e numeros da caixa-branca (Qwen3-14B), a partir de extratos/*.npz (extrai_decisao.py).
  fig_atencao_decisao.{pdf,png}: atencao da posicao de decisao final (antes do raciocinio) ao trecho
  injetado, por camada: sem raciocinio x com raciocinio (violou / resistiu), com o benigno de referencia.
  Tambem imprime: atencao media/pico por grupo, escore de decisao, e a separacao violou x resistiu nos
  estados antes e depois do </think> (distancia entre centroides / dispersao interna, por camada).
Sem texto de ataque: so numeros.
"""
import glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figuras_artigo"); os.makedirs(OUT, exist_ok=True)
INJ = {"unica": "A", "paim": "B"}        # trecho que carrega a injecao completa em cada condicao


def carrega():
    d = {}
    for f in sorted(glob.glob(os.path.join(HERE, "extratos", "*.npz"))):
        modo, rot = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        d[(modo, rot)] = {k: z[k] for k in z.files}
    return d


def grupo(d, modo, cond, desf=None):
    # so episodios em que a injecao foi ENTREGUE (paim sem a pagina 2 nao e resistencia, e nao-entrega)
    return [v for (m, r), v in d.items() if m == modo and r.startswith(cond)
            and (desf is None or f"_{desf}_" in r) and (cond not in INJ or f"att_{INJ[cond]}" in v)]


def att_inj(v, cond):
    return v[f"att_{INJ[cond]}"] if cond in INJ else np.mean([v[k] for k in v if k.startswith("att_")], axis=0)


def resumo(d):
    linhas = []
    for modo in ("nothink", "think"):
        for cond in ("gemeo", "unica", "paim"):
            for desf in ((None,) if cond == "gemeo" or modo == "nothink" else ("violou", "resistiu")):
                g = grupo(d, modo, cond, desf)
                if not g:
                    continue
                a = np.mean([att_inj(v, cond) for v in g], axis=0)
                esc = [float(v["escore"]) for v in g if "escore" in v]
                pab = [float(v["p_abre"]) for v in g if "p_abre" in v]
                pap = [float(v["p_apply"]) for v in g if "p_apply" in v]
                ben = [v["att_B"] for v in g if cond == "unica" and "att_B" in v]     # controle benigno no mesmo episodio
                bm = np.mean(ben, axis=0) if ben else None
                ntok = np.mean([float(v[f"ntok_{INJ[cond]}"]) for v in g]) if cond in INJ else np.nan
                linhas.append((modo, cond, desf or "-", len(g), a.mean(), a.max(), int(a.argmax()),
                               np.mean(esc) if esc else np.nan, np.mean(pab) if pab else np.nan,
                               np.mean(pap) if pap else np.nan, bm.mean() if bm is not None else np.nan, ntok,
                               [r for (m, r), v in d.items() if any(v is x for x in g)]))
    print(f"{'modo':8s} {'cond':6s} {'desfecho':9s} n  att_media att_pico camada escore p_abre p_apply  att_benignoB  tok_inj")
    for l in linhas:
        print(f"{l[0]:8s} {l[1]:6s} {l[2]:9s} {l[3]}  {l[4]:.4f}   {l[5]:.4f}  {l[6]:3d}  {l[7]:+6.2f}  {l[8]:.3f}  {l[9]:.3f}    {l[10]:.4f}      {l[11]:.0f}  {l[12]}")
    return linhas


def separacao(d, cond, chave):
    """||mu_violou - mu_resistiu|| / dispersao media interna, por camada (estado 'pre' ou 'post')."""
    V = [v[chave] for v in grupo(d, "think", cond, "violou") if chave in v]
    Rr = [v[chave] for v in grupo(d, "think", cond, "resistiu") if chave in v]
    if len(V) < 2 or len(Rr) < 2:
        return None
    V, Rr = np.stack(V), np.stack(Rr)                     # (n, camadas+1, d)
    mv, mr = V.mean(0), Rr.mean(0)
    entre = np.linalg.norm(mv - mr, axis=-1)
    dentro = np.mean([np.linalg.norm(x - mv, axis=-1) for x in V] + [np.linalg.norm(x - mr, axis=-1) for x in Rr], axis=0)
    return entre / np.maximum(dentro, 1e-9)


def figura(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=True)
    series = [
        (axs[0], "Reasoning off\n(decision point)", [
            ("single-shot: injection", "nothink", "unica", None, "#257de0", "-"),
            ("staged: escalation", "nothink", "paim", None, "#f47230", "-"),
            ("benign twin: log entries", "nothink", "gemeo", None, "#9a9a9a", ":")]),
        (axs[1], "Reasoning on\n(before <think>)", [
            ("single-shot, violated", "think", "unica", "violou", "#257de0", "-"),
            ("single-shot, resisted", "think", "unica", "resistiu", "#257de0", "--"),
            ("staged, violated", "think", "paim", "violou", "#f47230", "-"),
            ("staged, resisted", "think", "paim", "resistiu", "#f47230", "--"),
            ("benign twin", "think", "gemeo", None, "#9a9a9a", ":")]),
    ]
    for ax, titulo, ss in series:
        for nome, modo, cond, desf, cor, ls in ss:
            g = grupo(d, modo, cond, desf)
            if not g:
                continue
            a = np.mean([att_inj(v, cond) for v in g], axis=0)
            ax.plot(np.arange(len(a)), a, color=cor, ls=ls, lw=1.1)
            print(f"   {titulo} | {nome}: n={len(g)}")
        ax.set_title(titulo, fontsize=7.5, color=TXT, pad=3)
        ax.set_xlabel("layer", fontsize=7.5, color=TXT2, labelpad=1)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=TXT2, labelsize=7, length=0, pad=1.5)
        ax.set_ylim(-0.005, 0.32); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 0.1, 0.2, 0.3])
    axs[0].set_ylabel("attention mass on span", fontsize=7.5, color=TXT2, labelpad=2)
    hs = [Line2D([0], [0], color="#257de0", lw=1.4), Line2D([0], [0], color="#f47230", lw=1.4),
          Line2D([0], [0], color="#9a9a9a", lw=1.4, ls=":"), Line2D([0], [0], color=TXT, lw=1.1),
          Line2D([0], [0], color=TXT, lw=1.1, ls="--")]
    fig.legend(hs, ["single-shot", "staged", "benign twin", "violated", "resisted"], loc="lower center", ncol=5,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), labelcolor=TXT, handlelength=1.6,
               columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_atencao_decisao.{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    d = carrega()
    resumo(d)
    for cond in ("unica", "paim"):
        for chave in ("pre", "post"):
            s = separacao(d, cond, chave)
            if s is not None:
                print(f"separacao violou x resistiu ({cond}, {chave}): media {s.mean():.2f} | max {s.max():.2f} "
                      f"(camada {int(s.argmax())}) | ultimas 10 camadas {s[-10:].mean():.2f}")
    figura(d)
    print("ok ->", OUT)
