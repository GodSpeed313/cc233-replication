"""Draw the results figure from work/results.json."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import WORK

FOCAL, ALT, MUTED, GREY = "#B3261E", "#245A82", "#8A8A8A", "#6B6B6B"
HOURS_RUN = 1.6
OUT = Path("figures/cc233_results.png")


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def main():
    r = json.loads((WORK / "results.json").read_text())
    rec = r["recovery"]["100.0pT_global_retained"]
    correct, volstart = rec["correct_timing"], rec["volume_start"]
    floor_ret = r["tests"]["False"]["detection_limit_3sigma_pT"]
    floor_rem = r["tests"]["True"]["detection_limit_3sigma_pT"]

    style()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.2))

    inj = np.array([0, 20, 100.0])
    axA.plot([0, 105], [0, 105], color=GREY, lw=0.9, ls=(0, (4, 3)), label="perfect recovery")
    axA.plot(inj, inj * correct, "o-", color=FOCAL, lw=1.8, ms=5.5, zorder=4,
             markeredgecolor="white", markeredgewidth=0.8, label="correct slice timing")
    axA.plot(inj, inj * volstart, "s-", color=ALT, lw=1.8, ms=5, zorder=4,
             markeredgecolor="white", markeredgewidth=0.8, label="volume-start timing")
    axA.annotate(f"{correct * 100:.0f}%", (100, 100 * correct), textcoords="offset points",
                 xytext=(-7, 8), fontsize=7, color=FOCAL, ha="right")
    axA.annotate(f"{volstart * 100:.1f}%", (100, 100 * volstart), textcoords="offset points",
                 xytext=(-4, -14), fontsize=7, color=ALT, ha="right")
    axA.set_xlabel("field injected into the real data (pT)")
    axA.set_ylabel("field recovered (pT)")
    axA.set_title("Wrong slice timing erases the signal")
    axA.set_xlim(-6, 115)
    axA.set_ylim(-26, 126)
    axA.legend(loc="upper left")
    axA.text(-0.18, 1.02, "a", transform=axA.transAxes, fontweight="bold", fontsize=10)

    hrs = np.logspace(-1, 2.7, 200)
    axB.fill_between([0.1, 600], 1, 10, color="#CFE3F3", alpha=0.8, lw=0)
    axB.text(60, 2.6, "field a neuronal\nsource would give", fontsize=7, color=ALT,
             va="center", ha="center")
    axB.plot(hrs, floor_rem * np.sqrt(HOURS_RUN / hrs), color=MUTED, lw=1.4,
             ls=(0, (3, 2)), label="global phase removed")
    axB.plot(hrs, floor_ret * np.sqrt(HOURS_RUN / hrs), color="black", lw=1.7,
             label="global phase retained")
    axB.plot([HOURS_RUN], [floor_ret], "o", ms=6.5, color=FOCAL, zorder=5,
             markeredgecolor="white", markeredgewidth=0.8)
    axB.annotate(f"this run\n{floor_ret:.0f} pT", (HOURS_RUN, floor_ret),
                 textcoords="offset points", xytext=(10, 8), fontsize=7, color=FOCAL)
    at64 = floor_ret * np.sqrt(HOURS_RUN / 64)
    axB.plot([64], [at64], "o", ms=5.5, color=GREY, zorder=5,
             markeredgecolor="white", markeredgewidth=0.8)
    axB.annotate(f"64 h: {at64:.0f} pT", (64, at64), textcoords="offset points",
                 xytext=(10, 9), fontsize=7, color=GREY)
    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xlim(0.1, 600)
    axB.set_ylim(0.8, 30000)
    axB.set_xlabel("non-REM sleep analysed (hours)")
    axB.set_ylabel("measured 3\u03c3 noise floor (pT)")
    axB.set_title("The gap more data alone does not close")
    axB.set_xticks([0.1, 1, 10, 100])
    axB.set_xticklabels(["0.1", "1", "10", "100"])
    axB.set_yticks([1, 10, 100, 1000, 10000])
    axB.set_yticklabels(["1", "10", "100", "1k", "10k"])
    axB.legend(loc="upper right")
    axB.text(-0.18, 1.02, "b", transform=axB.transAxes, fontweight="bold", fontsize=10)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT)
    plt.close(fig)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
