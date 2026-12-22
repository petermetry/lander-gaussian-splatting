"""Procedural lunar terrain and physically motivated image rendering.

Terrain = fractal base + crater population (power-law sizes, depth/diameter and
rim shapes from fresh-to-degraded craters) + rock field (Golombek-type size
distribution).  Images = I/F from a Lunar-Lambert or Hapke surface with cast
shadows, then a simple camera (exposure, shot and read noise, 8-bit DN).
"""

import ctypes, os, subprocess
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

_here = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(_here, "_render.so")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(
    os.path.join(_here, "render.c")
):
    subprocess.check_call(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-shared",
            "-fPIC",
            os.path.join(_here, "render.c"),
            "-o",
            _so,
            "-lm",
        ]
    )
_lib = ctypes.CDLL(_so)
_fp = np.ctypeslib.ndpointer(np.float32, flags="C")
_f, _i = ctypes.c_float, ctypes.c_int
_lib.raycast.argtypes = [_fp, _i, _f, _f, _f, _f, _fp, _fp, _f, _f, _f, _i, _i, _f, _f, _fp]
_lib.shadow.argtypes = [_fp, _i, _f, _f, _f, _f, _f, _f, _fp]


class Terrain:
    """Square height field, z[row=y, col=x], centred on the origin."""

    def __init__(self, z, res, albedo=None, craters=None, rocks=None):
        self.z = np.ascontiguousarray(z, np.float32)
        self.res, self.n = float(res), z.shape[0]
        self.x0 = -0.5 * (self.n - 1) * self.res
        self.albedo = (
            np.full(z.shape, 0.12, np.float32) if albedo is None else albedo.astype(np.float32)
        )
        self.craters = np.zeros((0, 4)) if craters is None else craters  # x, y, D, freshness
        self.rocks = np.zeros((0, 4)) if rocks is None else rocks  # x, y, D, height
        self.zmax = float(self.z.max()) + 1e-3
        gy, gx = np.gradient(self.z, self.res)
        k = 1 / np.sqrt(1 + gx**2 + gy**2)
        self.nx, self.ny, self.nz = -gx * k, -gy * k, k

    def axis(self):
        return self.x0 + np.arange(self.n) * self.res

    def sample(self, img, x, y, order=1):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        out = map_coordinates(
            img,
            [(y.ravel() - self.x0) / self.res, (x.ravel() - self.x0) / self.res],
            order=order,
            mode="nearest",
        )
        return out.reshape(x.shape) if x.ndim else float(out[0])

    def slope_deg(self, baseline=None):
        z = self.z if baseline is None else gaussian_filter(self.z, baseline / self.res / 2.355)
        gy, gx = np.gradient(z, self.res)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def shadow(self, sun, pen=0.0047):
        lit = np.empty_like(self.z)
        _lib.shadow(self.z, self.n, self.res, self.zmax, *map(float, sun), pen, lit)
        return lit


def sun_vector(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def fractal(n, rng, beta=3.2, cut=1.0):
    """Gaussian random field with power spectrum k^-beta, zero mean, unit variance."""
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    k[0, 0] = 1
    a = np.maximum(k, cut / n) ** (-beta / 2)
    a[0, 0] = 0
    f = np.fft.irfft2(a * (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)), s=(n, n))
    return (f - f.mean()) / f.std()


def crater_profile(r, D, fresh):
    """Height at normalised radius r=dist/(D/2).  fresh in (0,1]: depth/D from 0.03 to 0.2."""
    d = D * (0.03 + 0.17 * fresh)
    rim = 0.22 * d
    inner = (d) * (r ** (2 + 1.2 * fresh)) - d + rim
    outer = rim * np.maximum(r, 1e-6) ** -3.0 * np.clip((3.2 - r) / 2.2, 0, 1)
    return np.where(r < 1, inner, outer)


def make_terrain(
    n=512,
    res=1.0,
    seed=0,
    relief=2.0,
    beta=4.0,
    dmin=None,
    dmax=None,
    density=0.12,
    slope_b=2.0,
    rock_k=0.0,
    rock_dmin=None,
    rock_dmax=2.0,
    albedo_var=0.08,
    tilt=0.0,
):
    """density: area fraction covered by craters.  rock_k: rock area fraction."""
    rng = np.random.default_rng(seed)
    L = n * res
    z = relief * fractal(n, rng, beta)
    dmin, dmax = dmin or 5 * res, dmax or L / 5
    ax = (np.arange(n) - (n - 1) / 2) * res
    craters, area = [], 0.0
    while area < density * L * L:  # N(>D) ~ D^-slope_b, truncated
        u = rng.random()
        D = (dmin**-slope_b - u * (dmin**-slope_b - dmax**-slope_b)) ** (-1 / slope_b)
        craters.append((*(rng.uniform(-L / 2, L / 2, 2)), D, rng.beta(1.3, 1.8)))
        area += np.pi * D * D / 4
    craters = np.array(sorted(craters, key=lambda c: -c[2])).reshape(-1, 4)
    bright = np.zeros((n, n))

    def window(x, y, R):
        j0, j1 = np.searchsorted(ax, [x - R, x + R])
        i0, i1 = np.searchsorted(ax, [y - R, y + R])
        return slice(i0, i1), slice(j0, j1), np.hypot(ax[None, j0:j1] - x, ax[i0:i1, None] - y)

    for x, y, D, fr in craters:
        si, sj, d = window(x, y, 1.6 * D)
        if d.size:
            r = d / (D / 2)
            z[si, sj] = z[si, sj] + crater_profile(r, D, fr)
            bright[si, sj] += 0.35 * fr**2 * np.exp(-(((r - 1) / 0.45) ** 2))
    rocks = []
    if rock_k > 0:  # cumulative area F(D) = k exp(-q D)
        rmin = rock_dmin or 2.5 * res
        q = 1.79 + 0.152 / rock_k
        Ds = np.linspace(rmin, rock_dmax, 400)
        dens = rock_k * q * np.exp(-q * Ds) / (np.pi * Ds**2 / 4)  # rocks / m^2 / m
        cum = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(Ds))])
        for u in rng.random(rng.poisson(cum[-1] * L * L)):
            D = np.interp(u * cum[-1], cum, Ds)
            x, y = rng.uniform(-L / 2, L / 2, 2)
            H, e, th = D * rng.uniform(0.4, 0.75), rng.uniform(0.7, 1.0), rng.uniform(0, np.pi)
            si, sj, d = window(x, y, 0.6 * D)
            if d.size:
                X, Y = ax[None, sj] - x, ax[si, None] - y
                u1, v1 = np.cos(th) * X + np.sin(th) * Y, (-np.sin(th) * X + np.cos(th) * Y) / e
                rr = np.hypot(u1, v1) / (D / 2)
                bump = np.where(rr < 1, H * np.sqrt(np.clip(1 - rr**3, 0, 1)), 0)
                base = z[si, sj]
                z[si, sj] = np.maximum(
                    base,
                    np.where(
                        rr < 1,
                        z[min(n - 1, int((y - ax[0]) / res)), min(n - 1, int((x - ax[0]) / res))]
                        + bump,
                        -1e9,
                    ),
                )
                bright[si, sj] += np.where(rr < 1, 0.35, 0)
                rocks.append((x, y, D, H))
    z = z + np.tan(np.radians(tilt)) * ax[None]
    alb = 0.12 * (1 + albedo_var * fractal(n, rng, 2.4) + bright)
    return Terrain(
        z - z.mean(), res, np.clip(alb, 0.03, 0.4), craters, np.array(rocks).reshape(-1, 4)
    )


# ---------------------------------------------------------------- photometry
def hapke(mu0, mu, g, w=0.28, b=0.27, B0=1.0, h=0.06):
    """Hapke (1993) bidirectional I/F for a smooth surface, one-term HG phase function."""
    P = (1 - b**2) / (1 - 2 * b * np.cos(g) + b**2) ** 1.5  # backscattering lobe
    B = B0 / (1 + np.tan(g / 2) / h)
    H = lambda x: (1 + 2 * x) / (1 + 2 * x * np.sqrt(1 - w))
    return w / 4 * mu0 / (mu0 + mu + 1e-6) * ((1 + B) * P + H(mu0) * H(mu) - 1)


def shade(ter, sun, view, x, y, lit=None, model="hapke"):
    """I/F at surface points for a unit vector (or array of vectors) to the viewer."""
    N = np.stack([ter.sample(a, x, y) for a in (ter.nx, ter.ny, ter.nz)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    mu0 = np.clip(N @ sun, 0, 1)
    mu = np.clip((N * view).sum(-1), 0.02, 1)
    g = np.arccos(np.clip((view * sun).sum(-1), -1, 1))
    if model == "hapke":
        v = hapke(mu0, mu, g) / 0.047
    elif model == "lambert":
        v = mu0
    else:  # Lunar-Lambert (McEwen)
        L = 1 - 0.019 * np.degrees(g) + 0.242e-3 * np.degrees(g) ** 2 - 1.46e-6 * np.degrees(g) ** 3
        v = 2 * L * mu0 / (mu0 + mu + 1e-6) + (1 - L) * mu0
    s = 1.0 if lit is None else ter.sample(lit, x, y)
    return ter.sample(ter.albedo, x, y) * v * s


def look_at(eye, target, up=(0, 0, 1)):
    """Camera-to-world rotation, camera x right, y down, z forward."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, (0, 1, 0))
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f], 1)


def render(ter, eye, R, f, w, h, sun, lit=None, model="hapke", tmax=None, ambient=0.004):
    """Returns I/F image, range image (nan = sky) and hit points (h,w,3)."""
    t = np.empty((h, w), np.float32)
    _lib.raycast(
        ter.z,
        ter.n,
        ter.res,
        ter.x0,
        ter.x0,
        ter.zmax,
        np.asarray(eye, np.float32),
        np.ascontiguousarray(R, np.float32),
        f,
        (w - 1) / 2,
        (h - 1) / 2,
        w,
        h,
        tmax or 6 * ter.n * ter.res,
        0.4 * ter.res,
        t,
    )
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    d = np.stack([u / f, v / f, np.ones_like(u)], -1)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True) @ np.asarray(R).T
    P = np.asarray(eye) + d * t[..., None]
    m = t > 0
    I = np.zeros((h, w))
    lit = ter.shadow(sun) if lit is None else lit
    I[m] = shade(
        ter, np.asarray(sun), -d[m], P[m][:, 0], P[m][:, 1], lit, model
    ) + ambient * ter.sample(ter.albedo, P[m][:, 0], P[m][:, 1])
    P[~m] = np.nan
    return I, np.where(m, t, np.nan), P


def camera_dn(I, rng, exposure=None, full_well=12000, read=12, blur=0.6):
    """I/F to 8-bit DN with PSF blur, shot noise, read noise and auto exposure."""
    I = gaussian_filter(I, blur)
    exposure = exposure or 0.85 / max(np.percentile(I, 99.0), 1e-6)
    e = np.clip(I * exposure, 0, 1) * full_well
    e = rng.poisson(e) + rng.normal(0, read, I.shape)
    return np.clip(e / full_well * 255, 0, 255).astype(np.uint8)
