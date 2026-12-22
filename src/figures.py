import json, pickle
from plotstyle import *
from run import *
import os

here = os.path.dirname(os.path.abspath(__file__))
OUT, F = os.path.join(here, "..", "results"), os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
S = json.load(open(f"{OUT}/selection.json"))["table"]
m, P = pickle.load(open(f"{OUT}/maps_slanted.pkl", "rb"))
ex = (-HALF, HALF, -HALF, HALF)
hs = lambda z: (
    lambda gy, gx: np.clip((0.6 + 0.7 * (-gx + gy)) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
)(*np.gradient(z, CELL))
zero = np.median((m["orbital"] - m["truth"])[m["seen"]])

fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.2))
K = (
    ("truth", "True ground"),
    ("orbital", "Orbital DEM, 5 m"),
    ("stereo", "Plane-sweep stereo"),
    ("splatting", "Gaussian splatting"),
)
for j, (k, t) in enumerate(K):
    ax[0, j].imshow(hs(m[k]), cmap="gray", vmin=0, vmax=1, origin="lower", extent=ex)
    ax[0, j].set_title(t)
    if j:
        d = m[k] - m["truth"]
        d = d - np.median(d[m["seen"]])
        im = ax[1, j].imshow(
            np.where(m["seen"], d, np.nan), cmap="RdBu", vmin=-1, vmax=1, origin="lower", extent=ex
        )
        ax[1, j].set_title(
            f"error, RMS {np.sqrt(np.nanmean(np.where(m['seen'], d, np.nan) ** 2)):.2f} m"
        )
c = m["cams"]
ax[1, 0].plot(c[:, 0], c[:, 2], "o-", color=C["blue"], ms=3)
ax[1, 0].plot([-20, 20], [0, 0], color="k", lw=3)
ax[1, 0].set(
    title="Camera positions", xlabel="x [m]", ylabel="altitude [m]", xlim=(-60, 25), ylim=(-5, 130)
)
fig.colorbar(im, ax=ax[1, 3], shrink=0.7, pad=0.03, label="height error [m]")
for a in [*ax[0], *ax[1, 1:]]:
    a.set(xticks=[-20, 0, 20], yticks=[-20, 0, 20])
[a.set_yticklabels([]) for a in [*ax[0, 1:], *ax[1, 2:]]]
fig.savefig(f"{F}/maps.png")
plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2), width_ratios=(1, 1, 1, 1.25))
a, b, k = m["views"][0]
hi = np.percentile(a, 99.7)
for x, im, t in (
    (ax[0], a, "Image kept out"),
    (ax[1], np.where(k, b, 0), "Rendered from splats"),
    (ax[2], np.where(k, b - a, 0) + hi / 2, "Difference"),
):
    x.imshow(im, cmap="gray", vmin=0, vmax=hi)
    x.set_title(t)
    noaxis(x)
x = [float(q) for q in S["smooth"]]
y = np.array(list(S["smooth"].values()))
ax[3].plot(x, y.mean(1), "o-", color=C["blue"], label="splatting")
u = [max(float(q), 0.5) * CELL for q in S["sigma"]]
y2 = np.array(list(S["sigma"].values()))
ax[3].set(
    xscale="log",
    xlabel="smoothing weight",
    ylabel="RMS error [m]",
    title="Choosing the smoothing",
    ylim=(0, None),
)
ax[3].set_xticks(x, [f"{q:g}" for q in x])
ax[3].minorticks_off()
fig.savefig(f"{F}/views.png")
plt.close(fig)

M = {
    "orbital": (C["grey"], "s", "orbital DEM"),
    "stereo": (C["orange"], "^", "stereo"),
    "splatting": (C["blue"], "o", "splatting"),
}
kinds = ["slanted", "vertical", "divert"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.7))
for a, k, t, s in (
    (ax[0], "rmse", "Height error, RMS [m]", 1),
    (ax[1], "slope_rmse", "Slope error, RMS [deg]", 1),
    (ax[2], "recall", "Hazards found [%]", 100),
    (ax[3], "hazard_m", "Hazards on the path [m]", 1),
):
    for i, (n, (c_, mk, l)) in enumerate(M.items()):
        for j, kd in enumerate(kinds):
            v = [s * r[n][k] for r in R if r["kind"] == kd]
            a.plot([j + 0.22 * (i - 1)] * len(v), v, mk, color=c_, ms=3, alpha=0.45, mew=0)
            a.plot(
                j + 0.22 * (i - 1),
                np.mean(v),
                mk,
                color=c_,
                ms=6.5,
                mec="k",
                mew=0.6,
                label=l if j == 0 else None,
            )
    a.set(title=t, xticks=range(3), xticklabels=kinds, ylim=(0, None))
    a.tick_params(axis="x", rotation=20)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax, "abcd")]
fig.savefig(f"{F}/results.png")
f = lambda n, k, kd=None: float(
    np.mean([r[n][k] for r in R if n in r and (kd is None or r["kind"] == kd)])
)
if __name__ == "__main__":
    for n in (
        "orbital",
        "stereo, navigation poses",
        "stereo",
        "splatting",
        "splatting, navigation poses",
        "splatting, navigation poses, refined in the fit",
        "splatting, no stereo start",
    ):
        print(
            "%-48s" % n,
            {
                kd: {
                    k: round(f(n, k, kd), 3)
                    for k in (
                        "rmse",
                        "median",
                        "slope_rmse",
                        "recall",
                        "precision",
                        "path_extra",
                        "hazard_m",
                    )
                }
                for kd in [None, *kinds]
                if any(n in r and (kd is None or r["kind"] == kd) for r in R)
            },
        )
    print(
        "pose",
        np.mean([r["pose_nav"] for r in R]),
        np.mean([r["pose_ba"] for r in R]),
        "psnr",
        np.mean([r["splatting"]["psnr"] for r in R]),
        "time",
        np.mean([r["splatting"]["time"] for r in R]),
        np.mean([r["stereo"]["time"] for r in R]),
        "tracks",
        np.mean([r["bundle"]["tracks"] for r in R]),
        "hazard frac",
        np.mean([r["hazard_frac"] for r in R]),
        "seen",
        [round(r["seen"], 2) for r in R],
    )
