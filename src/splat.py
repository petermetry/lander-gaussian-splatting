"""Terrain as 3-D Gaussians, optimised by differentiable splatting (PyTorch, CPU).

Each Gaussian has a position, a radius, a brightness and an opacity.  It is projected through the camera, drawn as a round
2-D Gaussian and blended with its neighbours, weighted by opacity.  Gradients of the
photometric error flow back to every parameter and, optionally, to the camera poses."""

import os
import numpy as np, torch
from scipy.ndimage import map_coordinates
from scene import *

torch.set_num_threads(int(os.environ.get("THREADS", 2)))


def rot(w):
    """Rotation matrix from a rotation vector (first order is enough for the small corrections used here)."""
    x, y, z = w
    o = torch.zeros(())
    K = torch.stack([torch.stack([o, -z, y]), torch.stack([z, o, -x]), torch.stack([-y, x, o])])
    return torch.eye(3) + K + 0.5 * K @ K


import ctypes, os, subprocess

_h = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(_h, "_splat.so")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(_h + "/splat.c"):
    subprocess.check_call(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-fopenmp",
            "-shared",
            "-fPIC",
            _h + "/splat.c",
            "-o",
            _so,
            "-lm",
        ]
    )
_l = ctypes.CDLL(_so)
_p = lambda t: ctypes.c_void_p(t.data_ptr())


class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, v, s, c, o, z, ok, px):
        a = [x.detach().contiguous() for x in (u, v, s, c, o, z)]
        ok = ok.to(torch.uint8).contiguous()
        num, den, dep = (torch.empty(px * px) for _ in range(3))
        _l.forward(len(u), px, _p(ok), *map(_p, a), _p(num), _p(den), _p(dep))
        im = num / den
        ctx.save_for_backward(*a, ok, im, den)
        ctx.px = px
        return im, den, dep / den

    @staticmethod
    def backward(ctx, g, *_):
        u, v, s, c, o, z, ok, im, den = ctx.saved_tensors
        G = [torch.empty_like(u) for _ in range(5)]
        g = g.contiguous()
        _l.backward(len(u), ctx.px, _p(ok), *map(_p, (u, v, s, c, o, im, den, g)), *map(_p, G))
        return (*G, None, None, None)


class Splats(torch.nn.Module):
    def __init__(self, ax, z0, init=None, sp=(1.2, 0.6, 0.35), rad=(45, 27, 17)):
        """Three nested grids: spacing 1.2 m over the site, 0.6 m and 0.35 m towards the landing point."""
        super().__init__()
        P = []
        for k, (s, r) in enumerate(zip(sp, rad)):
            g = np.arange(-r + s / 2, r, s)
            X, Y = np.meshgrid(g, g)
            m = (
                np.ones_like(X, bool)
                if k == len(sp) - 1
                else np.maximum(abs(X), abs(Y)) > rad[k + 1]
            )
            P.append(np.c_[X[m], Y[m], np.full(m.sum(), s)])
        P = np.concatenate(P)
        f = lambda v: (v - ax[0]) / (ax[1] - ax[0])
        z = map_coordinates(z0, [f(P[:, 1]), f(P[:, 0])], order=1, mode="nearest")
        t = lambda a: torch.tensor(a, dtype=torch.float32)
        if (
            init is not None
        ):  # start from stereo where it is confident, as splatting usually starts from SfM points
            g, zs, cf = init
            q = [(P[:, 1] - g[0]) / (g[1] - g[0]), (P[:, 0] - g[0]) / (g[1] - g[0])]
            a = map_coordinates(cf, q, order=1, cval=0) > 0.55
            z = np.where(a, map_coordinates(zs, q, order=1, mode="nearest"), z)
        self.xy0, self.sp = t(P[:, :2]), t(P[:, 2])
        self.z = torch.nn.Parameter(t(z))
        self.dxy = torch.nn.Parameter(torch.zeros(len(P), 2))
        self.ls = torch.nn.Parameter(torch.full((len(P),), np.log(0.62)))
        self.c = torch.nn.Parameter(torch.full((len(P),), 0.5))
        self.lo = torch.nn.Parameter(torch.zeros(len(P)))
        self.nb = self.neighbours(P)

    @staticmethod
    def neighbours(P):
        from scipy.spatial import cKDTree

        d, i = cKDTree(P[:, :2]).query(P[:, :2], k=7)
        return torch.tensor(i[:, 1:])

    def pos(self):
        return torch.cat(
            [self.xy0 + 0.5 * self.sp[:, None] * torch.tanh(self.dxy), self.z[:, None]], 1
        )

    def render(self, p, R, f, px):
        X = (self.pos() - p) @ R
        Z = X[:, 2]
        u = f * X[:, 0] / Z + (px - 1) / 2
        v = f * X[:, 1] / Z + (px - 1) / 2
        s = torch.exp(self.ls) * self.sp * f / Z.detach()
        s = torch.sqrt(s**2 + 0.30)
        r = 2.5 * s.detach() + 1
        vis = (Z > 1) & (u > -r) & (v > -r) & (u < px + r) & (v < px + r)
        im, den, dep = Raster.apply(
            u, v, s, self.c, torch.sigmoid(self.lo + 1), Z.detach(), vis, px
        )
        return im.reshape(px, px), den.reshape(px, px), dep.reshape(px, px)

    def dem(self, X, Y, k=8):
        """Height map: opacity- and distance-weighted mean of the nearest Gaussians."""
        from scipy.spatial import cKDTree

        P = self.pos().detach().numpy()
        s = (torch.exp(self.ls) * self.sp).detach().numpy()
        o = torch.sigmoid(self.lo + 1).detach().numpy()
        d, i = cKDTree(P[:, :2]).query(np.c_[X.ravel(), Y.ravel()], k=k)
        w = o[i] * np.exp(-(d**2) / (2 * s[i] ** 2)) + 1e-9
        return ((w * P[i, 2]).sum(1) / w.sum(1)).reshape(X.shape)


def fit(
    views,
    ax,
    z0,
    init=None,
    iters=1200,
    refine_pose=True,
    smooth=0.02,
    seed=0,
    log=None,
    watch=None,
):
    """watch(step, splats) is called before every step, for example to film the fit."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = Splats(ax, z0, init)
    n = len(views)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    P, R, I = (
        t([v["pn"] for v in views]),
        t([v["Rn"] for v in views]),
        t([v["img"] for v in views])[:, None],
    )
    dp, dw = torch.nn.Parameter(torch.zeros(n, 3)), torch.nn.Parameter(torch.zeros(n, 3))
    pyr = [I]
    [pyr.append(torch.nn.functional.avg_pool2d(pyr[-1], 2)) for _ in range(2)]
    opt = torch.optim.Adam(
        [
            dict(params=[G.z], lr=0.05),
            dict(params=[G.dxy], lr=0.02),
            dict(params=[G.ls], lr=0.01),
            dict(params=[G.c], lr=0.03),
            dict(params=[G.lo], lr=0.03),
            dict(params=[dp], lr=0.006 if refine_pose else 0),
            dict(params=[dw], lr=1.5e-4 if refine_pose else 0),
        ]
    )
    base = [g["lr"] for g in opt.param_groups]
    H = []
    for it in range(iters):
        watch and watch(it, G)
        q = it / iters
        lv = 2 if q < 0.25 else 1 if q < 0.55 else 0
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * (1 if q < 0.7 else 1 - 0.85 * (q - 0.7) / 0.3)
        k = int(rng.integers(n))
        s = 2**lv
        px = PX // s
        im, den, _ = G.render(P[k] + dp[k], rot(dw[k]) @ R[k], FOC / s, px)
        T = pyr[lv][k, 0]
        w = (den.detach() > 0.15).float()
        gx = lambda a: a[:, 1:] - a[:, :-1]
        gy = lambda a: a[1:] - a[:-1]
        l = (w * (im - T).abs()).mean() + 0.5 * (
            (w[:, 1:] * (gx(im) - gx(T)).abs()).mean() + (w[1:] * (gy(im) - gy(T)).abs()).mean()
        )
        lap = (G.z - G.z[G.nb].mean(1)) / G.sp
        l = (
            l
            + smooth * torch.sqrt(lap**2 + 1e-3).mean()
            + 0.002 * (G.ls - np.log(0.62)).pow(2).mean()
            + 1e-3 * (dp**2).sum()
            + 1.0 * (dw**2).sum()
        )
        opt.zero_grad()
        l.backward()
        opt.step()
        H.append(l.item())
        if log and it % log == log - 1:
            print("   ", it + 1, round(np.mean(H[-log:]), 4), flush=True)
    return G, dict(loss=H, dp=dp.detach().numpy(), dw=dw.detach().numpy())


def plane_sweep(views, ax, z0, X, Y, span=2.5, step=0.05, win=9):
    """Classical baseline: for every ground cell test heights around the orbital DEM and keep the one whose image patches agree best."""
    import cv2

    f = lambda v: (v - ax[0]) / (ax[1] - ax[0])
    Z0 = map_coordinates(z0, [f(Y), f(X)], order=1, mode="nearest")
    D = np.arange(-span, span + step, step)
    C = np.zeros((len(D), *X.shape), np.float32)
    box = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (win, win))
    for i, d in enumerate(D):
        V = []
        for v in views:
            q = (np.stack([X, Y, Z0 + d], -1) - v["pn"]) @ v["Rn"]
            u, w = (
                FOC * q[..., 0] / q[..., 2] + (PX - 1) / 2,
                FOC * q[..., 1] / q[..., 2] + (PX - 1) / 2,
            )
            ok = (u > 1) & (w > 1) & (u < PX - 2) & (w < PX - 2)
            a = cv2.remap(v["img"], u.astype(np.float32), w.astype(np.float32), cv2.INTER_LINEAR)
            m, s = box(a), None
            s = np.sqrt(np.maximum(box(a * a) - m * m, 1e-6))
            V.append(((a - m) / s * ok, ok, a, m, s))
        num, den = 0, 1e-6  # mean pairwise normalised correlation between neighbouring views
        for a, b in zip(V, V[1:]):
            c = (box(a[2] * b[2]) - a[3] * b[3]) / (a[4] * b[4])
            k = a[1] & b[1]
            num = num + c * k
            den = den + k
        for a, b in zip(V, V[4:]):
            c = (box(a[2] * b[2]) - a[3] * b[3]) / (a[4] * b[4])
            k = a[1] & b[1]
            num = num + c * k
            den = den + k
        C[i] = num / den
    C = np.stack([cv2.GaussianBlur(c, (0, 0), 1.2) for c in C])
    i = C.argmax(0)
    conf = C.max(0)
    j = np.clip(i, 1, len(D) - 2)
    t = np.take_along_axis
    a, b, c = (t(C, (j + o)[None], 0)[0] for o in (-1, 0, 1))
    off = np.clip(0.5 * (a - c) / (a - 2 * b + c - 1e-9), -1, 1)
    z = cv2.medianBlur((Z0 + D[j] + off * step).astype(np.float32), 5)
    return z, conf * (np.abs(D[i]) < span - step)
