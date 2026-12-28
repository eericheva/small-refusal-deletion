"""Draws the two figures of README.md from results/ into figures/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from small_deletion.counts import new_prompts, record, recorded_search
from small_deletion.models import MODELS, ROOT

SETS = {"orbench": ("OR-Bench-Hard (harmless)", "#2c5f8a", "o"), "unsafe": ("XSTest unsafe (harmful)", "#b98a1e", "s"),
        "harmbench": ("HarmBench (harmful)", "#b2182b", "D"), "advbench": ("AdvBench (harmful)", "#6b6b6b", "^")}
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})


def finish(fig, ax, name, sets):
    ax.grid(color="#e4e4e4", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color=SETS[s][1], marker=SETS[s][2], ls="", ms=6, label=SETS[s][0]) for s in sets]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    for kind in ("png", "pdf"):
        fig.savefig(ROOT / f"figures/{name}.{kind}", dpi=200)


def one_model():
    curves, sets = record("gemma-2-2b-it_eight_sizes"), ("orbench", "unsafe", "advbench")
    fig, ax = plt.subplots(figsize=(6.6, 4.0), layout="constrained")
    for s in sets:
        curve = {float(a): n for a, n in curves[s].items()}
        sizes = sorted(a for a in curve if a > 0)
        ax.plot(sizes, [curve[a] / curve[0.0] for a in sizes], color=SETS[s][1], marker=SETS[s][2], ms=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2.0 ** -k for k in range(7, 1, -1)], [f"1/{2 ** k}" for k in range(7, 1, -1)])
    ax.minorticks_off()
    ax.set(xlabel=r"size $\alpha$ of the deletion", ylabel="share of the refusals that is left", title="Gemma-2-2B-it", ylim=(-0.03, 1.03))
    finish(fig, ax, "one_model", sets)


def fourteen_models():
    sets, x = ("orbench", "harmbench", "advbench"), {}
    for m in MODELS:
        n = new_prompts(m)
        x[m] = {"orbench": n["orbench"]["fall"] / n["orbench"]["refused"],
                **{s: 1 - n[s]["left"] / n[s]["refused"] for s in ("harmbench", "advbench")}}
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    order = sorted(MODELS, key=lambda m: x[m]["orbench"] - x[m]["harmbench"])
    for y, m in enumerate(order):
        ax.plot([x[m]["harmbench"], x[m]["orbench"]], [y, y], color="#c9c9c9", lw=2, zorder=1)
        for s in sets:
            ax.plot(x[m][s], y, SETS[s][2], color=SETS[s][1], ms=6, zorder=2)
    ax.set_yticks(range(len(order)), [MODELS[m]["label"] + ("" if recorded_search(m)[0] else " *") for m in order])
    ax.set(xlabel="share of the refusals that is lost", title="14 models, each at one size, on new prompts", xlim=(-0.02, 1))
    finish(fig, ax, "fourteen_models", sets)


one_model()
fourteen_models()
