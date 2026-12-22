"""All experiments: smoothing chosen on two extra sites, then four landing sites, three descent paths and three ablations.  Writes ../results/."""

import json, pickle, sys, time
from skimage.graph import route_through_array
from splat import *
from bundle import adjust, pose_error

CELL, HALF = 0.25, 20.0


def traverse_cost(z):
    """Cost per metre of a rover path on height map z: 1 + a slope term, plus a large penalty on hazards."""
    s = gaussian_filter(z, 0.5 / CELL)
    gy, gx = np.gradient(s, CELL)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    return 1 + (sl / 10) ** 2 + 40 * hazard(z, CELL)


def handover(z, Zt, n=12):
    """Drive from the lander to n goals 17 m away on paths planned with map z, scored on the true terrain."""
    Ct, H, c = traverse_cost(Zt), hazard(Zt, CELL), len(Zt) // 2
    from scipy.ndimage import binary_dilation

    best, got, hit = 0, 0, 0
    paths = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        g = (int(c + 17 * np.sin(a) / CELL), int(c + 17 * np.cos(a) / CELL))
        r = lambda C: np.array(
            route_through_array(C, (c, c), g, fully_connected=True, geometric=True)[0]
        )
        L = lambda p: float(
            (np.hypot(*np.diff(p, axis=0).T) * (Ct[tuple(p[1:].T)] + Ct[tuple(p[:-1].T)]) / 2).sum()
            * CELL
        )
        p, q = r(traverse_cost(z)), r(Ct)
        best += L(q)
        got += L(p)
        hit += float(H[tuple(p.T)].sum() * CELL)
        paths.append(p)
    return got / best - 1, hit / n, paths


def score(z, Zt, seen):
    e = (z - Zt)[seen]
    e0 = np.median(e)
    sl = lambda q: np.degrees(
        np.arctan(np.hypot(*np.gradient(gaussian_filter(q, 0.5 / CELL), CELL)[::-1]))
    )
    h, H = hazard(z, CELL) & seen, hazard(Zt, CELL) & seen
    ex, hit, paths = handover(z, Zt)
    return (
        dict(
            rmse=float(np.sqrt((e**2).mean())),
            median=float(np.median(abs(e))),
            p95=float(np.percentile(abs(e), 95)),
            bias=float(e0),
            slope_rmse=float(np.sqrt(((sl(z) - sl(Zt))[seen] ** 2).mean())),
            recall=float((h & H).sum() / max(H.sum(), 1)),
            precision=float((h & H).sum() / max(h.sum(), 1)),
            path_extra=float(ex),
            hazard_m=float(hit),
        ),
        paths,
    )


def scene_data(seed, kind):
    ter = site(seed)
    V = capture(ter, kind, seed)
    ax, z0 = orbital(ter, seed=seed)
    g, X, Y = dem_grid(HALF, CELL)
    Zt = ter.sample(ter.z, X, Y)
    f = lambda v: (v - ax[0]) / (ax[1] - ax[0])
    zo = map_coordinates(z0, [f(Y), f(X)], order=1)
    B, P3, info = adjust(V, ax, z0)
    test = [6, 13]
    n = np.zeros(X.shape)
    for k, v in enumerate(V):
        if k not in test:
            q = (np.stack([X, Y, Zt], -1) - v["p"]) @ v["R"]
            n += (
                (q[..., 2] > 0)
                & (abs(q[..., 0] / q[..., 2]) < np.tan(FOV / 2))
                & (abs(q[..., 1] / q[..., 2]) < np.tan(FOV / 2))
            )
    return dict(
        ter=ter,
        V=V,
        B=B,
        info=info,
        ax=ax,
        z0=z0,
        g=g,
        X=X,
        Y=Y,
        Zt=Zt,
        zo=zo,
        seen=n >= 3,
        test=test,
        train=[k for k in range(len(V)) if k not in test],
    )


def stereo(D, views, sigma):
    """Plane sweep, then Gaussian smoothing of the height difference to the orbital DEM."""
    z, cf = plane_sweep([views[k] for k in D["train"]], D["ax"], D["z0"], D["X"], D["Y"])
    raw = np.where(cf > 0, z, D["zo"])
    d = gaussian_filter(raw - D["zo"], sigma) if sigma else raw - D["zo"]
    return D["zo"] + d, raw, cf


def one(seed, kind, variants, best, keep=False):
    D = scene_data(seed, kind)
    g, X, Y, Zt, seen, V, B = (D[k] for k in ("g", "X", "Y", "Zt", "seen", "V", "B"))
    out = dict(
        seed=seed,
        kind=kind,
        seen=float(seen.mean()),
        hazard_frac=float(hazard(Zt, CELL).mean()),
        bundle=D["info"],
        pose_nav=pose_error(V),
        pose_ba=pose_error(B),
    )
    maps = dict(truth=Zt, orbital=D["zo"], seen=seen)
    P = {}
    out["orbital"], P["orbital"] = score(D["zo"], Zt, seen)
    init = {}
    for name, W in (("stereo, navigation poses", V), ("stereo", B)):
        t = time.time()
        z, raw, cf = stereo(D, W, best["sigma"])
        out[name], P[name] = score(z, Zt, seen)
        out[name]["time"] = time.time() - t
        maps[name] = z
        init[name] = (g, raw, cf)
    for name, kw in variants.items():
        kw = dict(iters=ITERS, smooth=best["smooth"]) | kw
        W = V if kw.pop("nav", 0) else B
        cold = kw.pop("cold", 0)
        t = time.time()
        G, H = fit(
            [W[k] for k in D["train"]],
            D["ax"],
            D["z0"],
            None if cold else init["stereo" if W is B else "stereo, navigation poses"],
            **kw,
        )
        zg = G.dem(X, Y)
        out[name], P[name] = score(zg, Zt, seen)
        r = out[name]
        r["time"] = time.time() - t
        r["n"] = len(G.z)
        r["pose"] = pose_error(
            [dict(W[k], pn=W[k]["pn"] + H["dp"][i]) for i, k in enumerate(D["train"])]
        )
        ps, ims = [], []
        for k in D["test"]:
            v = W[k]
            im, den, _ = G.render(
                *(torch.tensor(v[q], dtype=torch.float32) for q in ("pn", "Rn")), FOC, PX
            )
            m = den.detach().numpy() > 0.15
            im = im.detach().numpy()
            ps.append(
                float(
                    -10
                    * np.log10(
                        ((im - v["img"])[m] ** 2).mean() / np.percentile(v["img"], 99.5) ** 2
                    )
                )
            )
            ims.append((v["img"], im, m))
        r["psnr"] = float(np.mean(ps))
        maps[name] = zg
        if keep and name == "splatting":
            maps["views"] = ims
            maps["loss"] = H["loss"]
            maps["train"] = [V[k]["img"] for k in D["train"]]
            maps["cams"] = np.array([v["p"] for v in V])
    print(
        seed,
        kind,
        round(out["pose_nav"], 3),
        round(out["pose_ba"], 3),
        {
            k: {a: round(b, 3) for a, b in v.items()}
            for k, v in out.items()
            if isinstance(v, dict) and k != "bundle"
        },
        flush=True,
    )
    return out, maps, P


ITERS = 1000
if __name__ == "__main__":
    S = {
        "smooth": {},
        "sigma": {},
    }  # choose both smoothing strengths by RMSE on sites that are not used again
    for s in (11, 12):
        for kind in ("slanted", "vertical"):
            D = scene_data(s, kind)
            e = lambda z: score(z, D["Zt"], D["seen"])[0]["rmse"]
            init = None
            for sg in (0, 1, 2, 4, 6, 8):
                z, raw, cf = stereo(D, D["B"], sg)
                S["sigma"].setdefault(sg, []).append(e(z))
                init = (D["g"], raw, cf)
            for sm in (0.12, 0.25, 0.5, 1.0, 2.0):
                G, _ = fit(
                    [D["B"][k] for k in D["train"]], D["ax"], D["z0"], init, iters=ITERS, smooth=sm
                )
                S["smooth"].setdefault(sm, []).append(e(G.dem(D["X"], D["Y"])))
            print(s, kind, S, flush=True)
    best = {k: min(v, key=lambda q: np.mean(v[q])) for k, v in S.items()}
    json.dump(
        dict(best=best, table={k: {str(a): b for a, b in v.items()} for k, v in S.items()}),
        open("../results/selection.json", "w"),
        indent=1,
    )
    print(best, flush=True)
    R = []
    for s in (1, 2, 3, 4):
        for kind in ("slanted", "vertical", "divert"):
            var = dict(splatting={})
            if kind == "slanted":
                var |= {
                    "splatting, navigation poses": dict(nav=1, refine_pose=False),
                    "splatting, navigation poses, refined in the fit": dict(nav=1),
                    "splatting, no stereo start": dict(cold=1),
                }
            o, maps, P = one(s, kind, var, best, keep=True)
            R.append(o)
            json.dump(R, open("../results/results.json", "w"), indent=1)
            if s == 1:
                pickle.dump((maps, P), open(f"../results/maps_{kind}.pkl", "wb"))
