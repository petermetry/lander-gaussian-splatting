"""Bundle adjustment of the descent images: SIFT tracks, navigation poses as priors, orbital DEM as a weak height prior."""

import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.ndimage import map_coordinates
from scene import *

rod = lambda w: cv2.Rodrigues(np.asarray(w, float))[0]


def project(X, p, R):
    q = (X - p) @ R
    return FOC * q[..., :2] / q[..., 2:] + (PX - 1) / 2


def tracks(views, h, gate=8.0, reach=5):
    """Match neighbouring images where a flat-ground prediction with the navigation poses says the feature should be."""
    S = cv2.SIFT_create(2500, contrastThreshold=0.012)
    F = []
    for v in views:
        k, d = S.detectAndCompute(np.clip(v["img"] * 170, 0, 255).astype(np.uint8), None)
        F.append((np.array([a.pt for a in k]), d))
    off = np.r_[0, np.cumsum([len(f[0]) for f in F])]
    par = np.arange(off[-1])

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(len(views)):
        for j in range(i + 1, min(len(views), i + reach + 1)):
            (a, da), (b, db) = F[i], F[j]
            d = np.c_[(a - (PX - 1) / 2) / FOC, np.ones(len(a))] @ views[i]["Rn"].T
            G = views[i]["pn"] + d * ((h - views[i]["pn"][2]) / d[:, 2])[:, None]
            u = project(G, views[j]["pn"], views[j]["Rn"])
            for m in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2):
                if (
                    len(m) == 2
                    and m[0].distance < 0.8 * m[1].distance
                    and np.linalg.norm(u[m[0].queryIdx] - b[m[0].trainIdx]) < gate
                ):
                    x, y = find(off[i] + m[0].queryIdx), find(off[j] + m[0].trainIdx)
                    par[max(x, y)] = min(x, y)
    T = {}
    for k in range(off[-1]):
        T.setdefault(find(k), []).append(k)
    cam = np.searchsorted(off, np.arange(off[-1]), side="right") - 1
    O = []
    n = 0
    for t in T.values():
        c = cam[t]
        if len(t) >= 3 and len(set(c)) == len(c):
            O += [(cam[k], n, *F[cam[k]][0][k - off[cam[k]]]) for k in t]
            n += 1
    return np.array(O), n


def adjust(views, ax, z0, dp=0.05, da=0.02, sig=0.35):
    """Returns views with refined poses (pn, Rn), and the triangulated points."""
    f = lambda q: (q - ax[0]) / (ax[1] - ax[0])
    hz = lambda x, y: map_coordinates(z0, [f(y), f(x)], order=1, mode="nearest")
    h = float(hz(np.zeros(1), np.zeros(1))[0])
    O, n = tracks(views, h)
    c, k, uv = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2:]
    m = len(views)
    P, R = np.array([v["pn"] for v in views]), np.array([v["Rn"] for v in views])
    d = np.einsum("nij,nj->ni", R[c], np.c_[(uv - (PX - 1) / 2) / FOC, np.ones(len(uv))])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    A = np.eye(3) - d[:, :, None] * d[:, None]
    M = np.zeros((n, 3, 3))
    b = np.zeros((n, 3))
    np.add.at(M, k, A)
    np.add.at(b, k, np.einsum("nij,nj->ni", A, P[c]))
    X = np.linalg.solve(M + 1e-9 * np.eye(3), b[..., None])[..., 0]
    ok = np.abs(X[:, 2] - hz(X[:, 0], X[:, 1])) < 4
    g = ok[k]
    c, uv = c[g], uv[g]
    k = (np.cumsum(ok) - 1)[k[g]]
    X = X[ok]
    n = len(X)

    def res(x):
        a, w, Y = x[: 3 * m].reshape(m, 3), x[3 * m : 6 * m].reshape(m, 3), x[6 * m :].reshape(n, 3)
        Rn = np.einsum("nij,njk->nik", np.array([rod(q * 1e-3) for q in w]), R)
        q = np.einsum("ni,nij->nj", Y[k] - P[c] - a[c], Rn[c])
        u = FOC * q[:, :2] / q[:, 2:] + (PX - 1) / 2
        r = (u - uv) / sig
        s = np.linalg.norm(r, axis=1, keepdims=True)
        r = r * np.sqrt(np.minimum(1, 2.5 / np.maximum(s, 1e-9)))
        return np.r_[
            r.ravel(),
            a.ravel() / dp,
            w.ravel() * 1e-3 / np.radians(da),
            (Y[:, 2] - hz(Y[:, 0], Y[:, 1])) / 1.5,
        ]

    J = lil_matrix((2 * len(c) + 6 * m + n, 6 * m + 3 * n), dtype=np.int8)
    i = np.arange(len(c))
    for e in (0, 1):
        for q in range(3):
            J[2 * i + e, 3 * c + q] = 1
            J[2 * i + e, 3 * m + 3 * c + q] = 1
            J[2 * i + e, 6 * m + 3 * k + q] = 1
    b = 2 * len(c)
    i = np.arange(6 * m)
    J[b + i, i] = 1
    i = np.arange(n)
    for q in range(3):
        J[b + 6 * m + i, 6 * m + 3 * i + q] = 1
    s = least_squares(
        res,
        np.r_[np.zeros(6 * m), X.ravel()],
        jac_sparsity=J,
        x_scale="jac",
        method="trf",
        max_nfev=25,
    )
    a, w = s.x[: 3 * m].reshape(m, 3), s.x[3 * m : 6 * m].reshape(m, 3)
    out = [dict(v, pn=v["pn"] + a[i], Rn=rod(w[i] * 1e-3) @ v["Rn"]) for i, v in enumerate(views)]
    r = res(s.x)[: 2 * len(c)] * sig
    return (
        out,
        s.x[6 * m :].reshape(n, 3),
        dict(tracks=n, obs=len(c), rms_px=float(np.sqrt((r**2).mean() * 2))),
    )


def pose_error(views):
    """RMS position error after removing the common shift (absolute position comes from elsewhere)."""
    e = np.array([v["pn"] - v["p"] for v in views])
    return float(np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean()))
