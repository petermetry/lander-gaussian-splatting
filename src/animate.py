"""The fit from grey spots to terrain (../figures/fit.gif), and a flight around the finished model (../figures/flyover.gif).  About 2 min."""

import sys
from plotstyle import *
from run import *

F = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
)
best = json.load(
    open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "selection.json")
    )
)["best"]
D = scene_data(1, "slanted")
Zt, seen, X, Y = D["Zt"], D["seen"], D["X"], D["Y"]
_, raw, cf = stereo(D, D["B"], best["sigma"])
STEPS = np.unique(np.r_[0, np.geomspace(1, 1000, 46).astype(int)])
vt = D["B"][D["test"][1]]
t_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
hs = lambda z: (
    lambda gy, gx: np.clip((0.6 + 0.7 * (-gx + gy)) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
)(*np.gradient(z, CELL))
SNAP = []


def snap(it, G):
    if it in STEPS:
        with torch.no_grad():
            im, den, _ = G.render(t_(vt["pn"]), t_(vt["Rn"]), FOC, PX)
        z = G.dem(X, Y)
        e = z - Zt
        e = e - np.median(e[seen])
        SNAP.append(
            (
                it,
                np.where(den.numpy() > 0.15, im.numpy(), 0),
                z,
                e,
                float(np.sqrt((e[seen] ** 2).mean())),
            )
        )


if __name__ == "__main__":
    G, H = fit(
        [D["B"][k] for k in D["train"]],
        D["ax"],
        D["z0"],
        (D["g"], raw, cf),
        iters=ITERS,
        smooth=best["smooth"],
        watch=snap,
    )
    snap(1000, G)
    print("height error", [(s[0], round(s[4], 3)) for s in SNAP[::9]], round(SNAP[-1][4], 3))
    ex = (-HALF, HALF, -HALF, HALF)
    fig = plt.figure(figsize=(8.0, 4.9), dpi=100)
    g = fig.add_gridspec(2, 3, height_ratios=(1.35, 1))
    ax = [fig.add_subplot(g[0, j]) for j in range(3)]
    b = fig.add_subplot(g[1, :2])
    a = fig.add_subplot(g[1, 2])
    hi = np.percentile(vt["img"], 99.7)
    i0 = ax[0].imshow(np.zeros((PX, PX)), cmap="gray", vmin=0, vmax=hi)
    i1 = ax[1].imshow(np.zeros(Zt.shape), cmap="gray", vmin=0, vmax=1, origin="lower", extent=ex)
    i2 = ax[2].imshow(np.zeros(Zt.shape), cmap="RdBu", vmin=-1, vmax=1, origin="lower", extent=ex)
    a.imshow(vt["img"], cmap="gray", vmin=0, vmax=hi)
    a.set_title("Real image of this view (held out)")
    for q, s in zip(
        ax, ("View drawn from the Gaussians", "Height map, shaded", "Height error, -1 to 1 m")
    ):
        q.set_title(s)
    [noaxis(q) for q in (*ax, a)]
    ln = b.plot([], [], color=C["blue"])[0]
    pt = b.plot([], [], "o", color=C["blue"])[0]
    b.set(
        xlim=(0.8, 1300),
        xscale="log",
        ylim=(0, 0.6),
        xlabel="optimisation step",
        title="Height error, RMS [m]",
    )
    b.axhline(score(D["zo"], Zt, seen)[0]["rmse"], color=C["grey"], ls=":", lw=1)
    b.text(
        1,
        score(D["zo"], Zt, seen)[0]["rmse"] + 0.01,
        "orbital elevation model",
        fontsize=7.5,
        color="#555",
    )

    def draw(i):
        it, im, z, e, r = SNAP[i]
        i0.set_data(im)
        i1.set_data(hs(z))
        i2.set_data(np.where(seen, e, np.nan))
        ln.set_data([max(s[0], 0.9) for s in SNAP[: i + 1]], [s[4] for s in SNAP[: i + 1]])
        pt.set_data([max(it, 0.9)], [r])

    movie(
        f"{F}/fit.gif",
        fig,
        draw,
        len(SNAP),
        fps=6,
        colors=96,
        dither="bayer:bayer_scale=5",
        hold=2.5,
    )
    plt.close(fig)

    # views from places where no photo was taken
    fig = plt.figure(figsize=(6.4, 4.0), dpi=100)
    q = fig.add_axes((0, 0, 1, 1))
    W_, H_, f_ = 640, 400, 520.0
    im = q.imshow(np.zeros((H_, W_)), cmap="gray", vmin=0, vmax=hi)
    q.axis("off")
    zc = float(np.median(SNAP[-1][2]))

    def fly(i):
        th = 2 * np.pi * i / 48
        e = np.array([30 * np.cos(th), 30 * np.sin(th), zc + 26.0])
        R = look_at(e, np.array([0, 0, zc]))
        with torch.no_grad():
            a, den, _ = G.render(t_(e), t_(R), f_, W_)
        k = (W_ - H_) // 2
        im.set_data(np.where(den.numpy() > 0.02, a.numpy(), 0)[k : k + H_])

    movie(f"{F}/flyover.gif", fig, fly, 48, fps=8, colors=40, dither="none", hold=0, width=480)
