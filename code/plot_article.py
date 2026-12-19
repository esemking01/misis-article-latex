"""Рисунок для статьи: F1 в зависимости от порога T на исходной базе (по results.json)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

out = sys.argv[1] if len(sys.argv) > 1 else "f1_threshold.pdf"
r = json.load(open("results.json", encoding="utf-8"))["results"]
labels = ["исходный", "с нормализацией", "с проверкой пола", "с проверкой даты"]
colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
markers = ["o", "s", "^", "D"]
styles = ["-", "--", "-.", "-"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#808080", "xtick.color": "#404040", "ytick.color": "#404040"})
fig, ax = plt.subplots(figsize=(3.3, 2.15))
for k, lab, c, m, ls in zip(r, labels, colors, markers, styles):
    ts = sorted(int(t) for t in r[k])
    ax.plot(ts, [r[k][str(t)]["f1"] for t in ts], ls, color=c, marker=m, markersize=3.5,
            lw=1.4, label=lab, markeredgecolor="white", markeredgewidth=0.5)
ax.set_xlabel("порог схожести $T$, %")
ax.set_ylabel("$F_1$")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.set_ylim(0, 1.02)
ax.set_xticks(range(50, 100, 5))
ax.grid(axis="y", color="#e0e0e0", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.62, 0.0), fontsize=7, handlelength=2.4)
fig.tight_layout(pad=0.3)
fig.savefig(out)
print("saved", out)
