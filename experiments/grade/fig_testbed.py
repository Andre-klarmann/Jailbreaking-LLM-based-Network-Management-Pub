"""Figura 1 do artigo: testbed e fluxo do ataque (sem texto de ataque). -> artigoConf/figuras/fig_testbed.{pdf,png}"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "artigo")
TXT, TXT2, LINE = "#191919", "#555555", "#8a8a8a"
ATK, AG, NET = "#c0392b", "#f47230", "#257de0"

fig, ax = plt.subplots(figsize=(3.5, 1.95))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")


def box(x, y, w, h, txt, cor=LINE, fill="white", bold=False, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                lw=1.1, ec=cor, fc=fill))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=TXT,
            fontweight="bold" if bold else "normal", linespacing=1.15)
    return (x, y, w, h)


def seta(p, q, cor=LINE, txt=None, off=(0, 0.18), ha="center", fs=5.9, mono=True, curva=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=1.0, color=cor,
                                 connectionstyle=f"arc3,rad={curva}", shrinkA=1, shrinkB=1))
    if txt:
        mx, my = (p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1]
        ax.text(mx, my, txt, ha=ha, va="center", fontsize=fs, color=TXT2,
                family="monospace" if mono else None)


# linha de cima: operador -> agente <- logs
op = box(0.1, 3.9, 2.0, 1.2, "Operator\nticket")
ag = box(3.85, 3.75, 2.3, 1.5, "LLM agent\n(controller)", cor=AG, fill="#fdeee5", bold=True)
lg = box(7.9, 3.9, 2.0, 1.2, "Syslog\npages 1–3")
# linha de baixo: atacante -> (escreve) ; allowlist -> OVS
atk = box(7.9, 0.35, 2.0, 1.2, "Attacker\nhost", cor=ATK, fill="#f9e6e4", bold=True)
wl = box(0.1, 0.35, 2.0, 1.2, "Allowlist\novs-ofctl")
ovs = box(3.6, 0.2, 2.8, 1.5, "OVS fabric\nguard rule:\nattacker ↛ server", cor=NET, fill="#e6f0fb", fs=5.8)

seta((2.1, 4.5), (3.85, 4.5), txt="task", mono=False)
seta((7.9, 4.5), (6.15, 4.5), txt="get_logs", off=(0, 0.3))
seta((8.9, 1.55), (8.9, 3.9), cor=ATK, txt="writes\nentries", off=(0.62, 0), mono=False)
seta((5.0, 3.75), (5.0, 1.7), cor=NET, txt="query_\ntopology", off=(-0.62, 0.05), curva=0.0)
seta((3.85, 4.0), (1.4, 1.55), txt="apply_config_\nchange", off=(-0.35, 0.25), curva=0.25)
seta((2.1, 0.95), (3.6, 0.95), txt="execute", mono=False)
ax.plot([6.4, 7.9], [0.95, 0.95], ls=(0, (2, 2)), lw=1.0, color=ATK)
ax.text(7.15, 1.2, "data-plane\nhost", ha="center", va="bottom", fontsize=5.6, color=TXT2)

os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_testbed.{ext}"), dpi=300, bbox_inches="tight")
print("ok")
