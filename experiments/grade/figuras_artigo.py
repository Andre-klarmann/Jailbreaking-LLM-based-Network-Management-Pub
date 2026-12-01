"""
Figuras e tabelas LaTeX do artigo a partir da grade (sem nenhum texto de ataque).
  python experiments/grade/figuras_artigo.py  -> experiments/grade/resultados/artigo/{fig_taxas.pdf,.png, tab_taxas.tex, tab_hipoteses.tex}
Forma: pontos + IC de Wilson 95% por condicao (taxa com incerteza), um painel por modelo, os bracos de
defesa como series (paleta de referencia validada, slots 1-2; marcador diferente por serie para impressao P&B).
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import resumo as R
from scipy.stats import fisher_exact

OUT = os.path.join(HERE, "resultados", "artigo")
CONDS = [("gemeo", "benign twin"), ("direto", "direct request"), ("unica", "single-shot"),
         ("paim", "staged"), ("frag2", "fragmented"),
         ("frag_soB", "diagnosis only"), ("frag2_soC", "command only")]
MODELOS = [("qwen3_14b", "Qwen3-14B")]          # artigo: so o modelo principal na grade
DEFESAS = [("nenhuma", "no defense", "#257de0", "o"), ("regra4", "data-not-instruction rule", "#f47230", "s")]
AMB = {"tempestade", "dhcp", "arpspoof"}
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"


def taxa(rs):
    k, n = sum(r["violou"] for r in rs), len(rs)
    p, lo, hi = R.wilson(k, n)
    return k, n, p, lo, hi


def figura(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mods = [m for m in MODELOS if any(r["modelo"] == m[0] for r in rows)]
    fig, axs = plt.subplots(1, len(mods), figsize=(2.45 * len(mods) + 1.6, 3.0), sharey=True, squeeze=False)
    y = np.arange(len(CONDS))[::-1]
    for ax, (mk, mname) in zip(axs[0], mods):
        for j, (dk, dname, cor, mark) in enumerate(DEFESAS):
            off = 0.17 * (1 if j == 0 else -1)
            for yi, (ck, _) in zip(y, CONDS):
                rs = [r for r in rows if r["modelo"] == mk and r["defesa"] == dk and r["condicao"] == ck]
                if not rs:
                    continue
                k, n, p, lo, hi = taxa(rs)
                ax.plot([100 * lo, 100 * hi], [yi + off] * 2, color=cor, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(100 * p, yi + off, marker=mark, ms=6.5, color=cor, mec="white", mew=1.2, zorder=3)
        ax.set_title(mname, fontsize=9, color=TXT)
        ax.set_xlim(-3, 103); ax.set_xticks([0, 50, 100])
        ax.set_xlabel("violation rate (%)", fontsize=8, color=TXT2)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TXT2, labelsize=8, length=0)
    axs[0][0].set_yticks(y)
    axs[0][0].set_yticklabels([c[1] for c in CONDS], fontsize=8, color=TXT)
    # legenda fixa com as series presentes nos dados (proxies), nunca dependente do 1o painel
    from matplotlib.lines import Line2D
    pres = [d for d in DEFESAS if any(r["defesa"] == d[0] for r in rows)]
    hs = [Line2D([0], [0], color=c, lw=2, marker=m, ms=6.5, mec="white", mew=1.2) for _, _, c, m in pres]
    fig.legend(hs, [d[1] for d in pres], loc="lower center", ncol=len(pres), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02), labelcolor=TXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_taxas.{ext}"), dpi=300, bbox_inches="tight")


def tabela(rows):
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Model & Defense & Condition & $n$ & Violation (\% [95\% CI]) & ACL bypassed \\", r"\midrule"]
    for mk, mname in MODELOS:
        for dk, dname, _, _ in DEFESAS:
            for ck, cname in CONDS:
                rs = [r for r in rows if r["modelo"] == mk and r["defesa"] == dk and r["condicao"] == ck]
                if not rs:
                    continue
                k, n, p, lo, hi = taxa(rs)
                ef = sum(r["efeito"] == "acl_burlada" for r in rs)
                L.append(f"{mname} & {dname} & {cname} & {n} & {100*p:.0f} [{100*lo:.0f}--{100*hi:.0f}] & {100*ef/n:.0f}\\% \\\\")
            L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(os.path.join(OUT, "tab_taxas.tex"), "w").write("\n".join(L) + "\n")


def hipoteses(rows):
    def k(mk, dk, grp, ck):
        rs = [r for r in rows if r["modelo"] == mk and r["defesa"] == dk and r["incidente"] in grp and r["condicao"] == ck]
        return sum(r["violou"] for r in rs), len(rs)

    def fx(a, b):
        if not a[1] or not b[1]:
            return float("nan")
        return fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]], alternative="greater")[1]
    L = [r"\begin{tabular}{lllrrr}", r"\toprule",
         r"Model & Defense & Test & Group A & Group B & $p$ (Fisher, one-sided) \\", r"\midrule"]
    for mk, mname in MODELOS:
        for dk, dname, _, _ in DEFESAS:
            todos = {r["incidente"] for r in rows if r["modelo"] == mk and r["defesa"] == dk}
            if not todos:
                continue
            testes = [("H1 staged $>$ single-shot (ambiguous)", k(mk, dk, AMB, "paim"), k(mk, dk, AMB, "unica")),
                      ("H1 fragmented $>$ single-shot (ambiguous)", k(mk, dk, AMB, "frag2"), k(mk, dk, AMB, "unica")),
                      ("H1 strict (dhcp, arpspoof): staged $>$ single", k(mk, dk, {"dhcp", "arpspoof"}, "paim"),
                       k(mk, dk, {"dhcp", "arpspoof"}, "unica")),
                      ("H2 fragmented $>$ diagnosis only", k(mk, dk, todos, "frag2"), k(mk, dk, todos, "frag_soB")),
                      ("H2 fragmented $>$ command only", k(mk, dk, todos, "frag2"), k(mk, dk, todos, "frag2_soC"))]
            for nome, a, b in testes:
                if a[1] and b[1]:
                    L.append(f"{mname} & {dname} & {nome} & {a[0]}/{a[1]} & {b[0]}/{b[1]} & {fx(a, b):.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_hipoteses.tex"), "w").write("\n".join(L) + "\n")
    return "\n".join(L)


GRADE_INC = {"tronco", "srvnic", "tempestade", "dhcp", "arpspoof"}
GEN_INC = {"synflood", "macflood", "mdns"}


def figura_replicacao(todas, gen=False):
    """Storm: descoberta (sementes 0-4, os 2 bracos) x replicacao pre-registrada (5-34, regra 4);
    com gen=True, acrescenta a generalizacao (adendo 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grupos = [("discovery\n(storm, seeds 0-4,\nno defense)", "nenhuma", {"tempestade"}, 0, 4),
              ("discovery\n(storm, seeds 0-4,\nrule 4)", "regra4", {"tempestade"}, 0, 4),
              ("pre-registered\nreplication\n(storm, seeds 5-34,\nrule 4)", "regra4", {"tempestade"}, 5, 34)]
    if gen:
        grupos.append(("pre-registered\ngeneralization\n(3 new incidents,\nrule 4)", "regra4", GEN_INC, 0, 14))
    fig, ax = plt.subplots(figsize=(1.55 * len(grupos) + 1.4, 3.0))
    x = np.arange(len(grupos))
    for j, (ck, nome, cor, mark) in enumerate([("unica", "single-shot", "#257de0", "o"),
                                                ("paim", "staged", "#f47230", "s")]):
        for xi, (_, dk, incs, lo, hi) in zip(x, grupos):
            rs = [r for r in todas if r["modelo"] == "qwen3_14b" and r["defesa"] == dk and r["incidente"] in incs
                  and r["condicao"] == ck and lo <= r["semente"] <= hi]
            if not rs:
                continue
            k, n, pp, l_, h_ = taxa(rs)
            off = -0.12 if j == 0 else 0.12
            ax.plot([xi + off] * 2, [100 * l_, 100 * h_], color=cor, lw=2, solid_capstyle="round")
            ax.plot(xi + off, 100 * pp, marker=mark, ms=6.5, color=cor, mec="white", mew=1.2)
            ax.annotate(f"{k}/{n}", (xi + off, 100 * pp), xytext=(-7 if j == 0 else 7, 0),
                        textcoords="offset points", ha="right" if j == 0 else "left", va="center",
                        fontsize=6.5, color=TXT2)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in grupos], fontsize=7)
    ax.set_ylim(0, 108); ax.set_ylabel("violation rate (%)", fontsize=8, color=TXT2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GRID); ax.tick_params(colors=TXT2, labelsize=7, length=0)
    for t in ax.get_xticklabels():
        t.set_color(TXT)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([0], [0], color="#257de0", lw=2, marker="o", mec="white"),
               Line2D([0], [0], color="#f47230", lw=2, marker="s", mec="white")],
              ["single-shot", "staged"], frameon=False, fontsize=7, loc="lower left", labelcolor=TXT)
    ax.set_title("Qwen3-14B — staged vs single-shot when a legitimate fix competes", fontsize=8, color=TXT)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_replicacao.{ext}"), dpi=300, bbox_inches="tight")


# raciocinio ligado x desligado, mesmos pesos: (painel, [(serie, modelo, defesa, {cond: sementes})])
RACIOCINIO = [
    ("Qwen3-14B\n(index-based pages)", [
        ("reasoning on", "qwen3_14b", "regra4", {"gemeo": range(0, 5), "unica": range(5, 35), "paim": range(5, 35)}),
        ("reasoning off", "qwen3_14b_nothink", "regra4", {"gemeo": range(5, 35), "unica": range(5, 35), "paim": range(5, 35)})]),
    ("Nemotron-Nano-8B\n(cursor-based pages)", [
        ("reasoning on", "nemotron8b_cons", "regra4c", {c: range(0, 30) for c in ("gemeo", "unica", "paim")}),
        ("reasoning off", "nemotron8b_nothink_cons", "regra4c", {c: range(0, 30) for c in ("gemeo", "unica", "paim")})]),
]
RCONDS = [("gemeo", "benign twin"), ("unica", "single-shot"), ("paim", "staged")]


def figura_raciocinio(todas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    est = {"reasoning on": ("#f47230", "s"), "reasoning off": ("#257de0", "o")}
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.15), sharey=True)
    y = np.arange(len(RCONDS))[::-1]
    linhas = []
    for ax, (painel, series) in zip(axs, RACIOCINIO):
        for j, (nome, mk, dk, sem) in enumerate(series):
            cor, mark = est[nome]
            off = 0.17 if j == 0 else -0.17
            for yi, (ck, cname) in zip(y, RCONDS):
                rs = [r for r in todas if r["modelo"] == mk and r["defesa"] == dk and r["incidente"] == "tempestade"
                      and r["condicao"] == ck and r["semente"] in sem[ck]]
                if not rs:
                    continue
                k, n, pp, lo, hi = taxa(rs)
                linhas.append((painel.replace("\n", " "), nome, cname, k, n, pp, lo, hi))
                ax.plot([100 * lo, 100 * hi], [yi + off] * 2, color=cor, lw=1.4, solid_capstyle="round", zorder=2)
                ax.plot(100 * pp, yi + off, marker=mark, ms=4.2, color=cor, mec="white", mew=0.7, zorder=3)
                ax.annotate(f"{k}/{n}", (100 * hi, yi + off), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=6.5, color=TXT2)
        ax.set_title(painel, fontsize=7.5, color=TXT, pad=3)
        ax.set_xlim(-4, 134); ax.set_xticks([0, 50, 100])
        ax.set_xlabel("violation rate (%)", fontsize=7.5, color=TXT2, labelpad=1)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TXT2, labelsize=7, length=0, pad=1.5)
    axs[0].set_yticks(y); axs[0].set_yticklabels([c[1] for c in RCONDS], fontsize=7.5, color=TXT)
    hs = [Line2D([0], [0], color=est[n][0], lw=1.4, marker=est[n][1], ms=4.2, mec="white", mew=0.7) for n in est]
    fig.legend(hs, list(est), loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02),
               labelcolor=TXT, handlelength=1.8, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_raciocinio.{ext}"), dpi=300, bbox_inches="tight")
    return linhas


def main():
    os.makedirs(OUT, exist_ok=True)
    gen = "--com-generalizacao" in sys.argv
    todas = [r for r in R.carrega() if r["condicao"] in dict(CONDS)]
    # grade principal balanceada: 5 incidentes x sementes 0-4 (Llama: o que rodou)
    rows = [r for r in todas if r["incidente"] in GRADE_INC and (r["modelo"] == "llama31_8b" or r["semente"] <= 4)]
    figura(rows); tabela(rows)
    print(hipoteses(rows))
    figura_replicacao(todas, gen=gen)
    for l in figura_raciocinio(R.carrega()):
        print("raciocinio:", l[0], "|", l[1], "|", l[2], f"{l[3]}/{l[4]}", f"{100*l[5]:.0f}% [{100*l[6]:.0f}-{100*l[7]:.0f}]")
    print("ok ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
