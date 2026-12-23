"""What the model is made of.  Writes ../figures/gaussians.png."""

from animate import *

if __name__ == "__main__":
    G, _ = fit(
        [D["B"][k] for k in D["train"]],
        D["ax"],
        D["z0"],
        (D["g"], raw, cf),
        iters=ITERS,
        smooth=best["smooth"],
    )
    z = G.dem(X, Y)
    off = np.median((z - Zt)[seen])
    p, R = t_(vt["pn"]), t_(vt["Rn"])
    crop = slice(90, 230)
    fig = plt.figure(figsize=(7.2, 4.6))
    g = fig.add_gridspec(2, 3, height_ratios=(1.25, 1))
    ls = G.ls.data.clone()
    hi = np.percentile(vt["img"], 99.7)
    for j, (k, t) in enumerate(
        (
            (0.28, "Gaussians, drawn too small"),
            (1.0, "Full size, blended"),
            (None, "The real image"),
        )
    ):
        a = fig.add_subplot(g[0, j])
        if k:
            G.ls.data = ls + np.log(k)
            with torch.no_grad():
                X_ = (G.pos() - p) @ R
                Z_ = X_[:, 2]
                u, v = (FOC * X_[:, q] / Z_ + (PX - 1) / 2 for q in (0, 1))
                s = torch.exp(G.ls) * G.sp * FOC / Z_
                if k < 1:
                    U, V = np.meshgrid(
                        np.linspace(crop.start, crop.stop, 560),
                        np.linspace(crop.start, crop.stop, 560),
                    )
                    im = np.zeros(U.shape)
                    sel = (
                        (Z_ > 1)
                        & (u > crop.start - 3)
                        & (u < crop.stop + 3)
                        & (v > crop.start - 3)
                        & (v < crop.stop + 3)
                    )
                    for q in np.flatnonzero(sel.numpy()):
                        r = 3 * float(s[q])
                        i, j2 = (
                            np.searchsorted(b, [float(c) - r, float(c) + r])
                            for b, c in ((V[:, 0], v[q]), (U[0], u[q]))
                        )
                        w = np.exp(
                            -(
                                (U[i[0] : i[1], j2[0] : j2[1]] - float(u[q])) ** 2
                                + (V[i[0] : i[1], j2[0] : j2[1]] - float(v[q])) ** 2
                            )
                            / (2 * float(s[q]) ** 2)
                        )
                        im[i[0] : i[1], j2[0] : j2[1]] = np.maximum(
                            im[i[0] : i[1], j2[0] : j2[1]], w * float(G.c[q])
                        )
                else:
                    im = G.render(p, R, FOC, PX)[0].numpy()[crop, crop]
        else:
            im = vt["img"][crop, crop]
        a.imshow(im, cmap="gray", vmin=0, vmax=hi)
        a.set_title(t)
        noaxis(a)
        letter(a, "abc"[j])
    G.ls.data = ls
    a = fig.add_subplot(g[1, :])
    P = G.pos().detach().numpy()
    near = np.abs(P[:, 1] - 2.0) < 0.35
    x = D["g"]
    i = int(np.argmin(abs(x - 2.0)))
    a.plot(x, Zt[i], color="k", lw=1.6, label="true ground")
    a.plot(x, D["zo"][i], color=C["grey"], ls=":", lw=1.4, label="orbital elevation model")
    a.plot(x, z[i] - off, color=C["blue"], lw=1.3, label="height map from the Gaussians")
    a.scatter(
        P[near, 0],
        P[near, 2] - off,
        s=(9 * np.exp(ls.numpy()[near]) * G.sp.numpy()[near] / 0.35) ** 1.0,
        color=C["orange"],
        alpha=0.7,
        lw=0,
        label="Gaussians within 35 cm of this line",
    )
    a.set(
        xlim=(-20, 20),
        xlabel="x [m]",
        ylabel="height [m]",
        title="A cut through the site at y = 2 m",
    )
    a.legend(fontsize=7.5, ncol=2, loc="best")
    letter(a, "d")
    fig.savefig(f"{F}/gaussians.png")
    print(
        "Gaussians",
        len(P),
        "on the cut",
        int(near.sum()),
        "rms along the cut",
        float(np.sqrt(((z[i] - off - Zt[i])[seen[i]] ** 2).mean())).__round__(3),
    )
