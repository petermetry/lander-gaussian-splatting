"""Landing site, descent images with navigation errors, and the coarse orbital DEM known before landing."""

from lunar import *

SIZE, TRES = 90.0, 0.15  # site width [m], truth resolution
PX, FOV = 288, np.radians(50)
FOC = PX / 2 / np.tan(FOV / 2)
SUN = sun_vector(35, 28)


def site(seed):
    return make_terrain(
        int(SIZE * 1.6 / TRES),
        TRES,
        seed,
        relief=1.0,
        dmin=2.0,
        dmax=30,
        density=0.30,
        rock_k=0.03,
        rock_dmin=0.6,
        rock_dmax=2.2,
        albedo_var=0.10,
    )


def descent(kind, n=18):
    """Camera positions.  'slanted': 55 m of ground track between 120 and 25 m altitude.  'vertical': straight down.  'divert': vertical, then a 25 m sidestep."""
    h = np.geomspace(120, 25, n)
    u = (h - 25) / 95
    if kind == "slanted":
        return np.c_[-55 * u, 12 * u, h]
    if kind == "vertical":
        return np.c_[0 * u, 0 * u, h]
    return np.c_[-25 * np.clip((h - 45) / 25, 0, 1), 6 * np.clip((h - 45) / 25, 0, 1), h]


def capture(ter, kind, seed, dp=0.05, da=0.02):
    """Images and noisy poses (dp [m], da [deg]) relative to each other, as visual-inertial odometry provides them."""
    rng = np.random.default_rng(seed + 50)
    lit = ter.shadow(SUN)
    out = []
    for p in descent(kind):
        p = p + [0, 0, ter.sample(ter.z, 0, 0)]
        a = np.radians(3) * rng.normal(size=2)
        tgt = np.array([p[0] * 0.35, p[1] * 0.35, 0]) + [p[2] * a[0], p[2] * a[1], 0]
        R = look_at(p, tgt, (0, 1, 0))
        I, r, X = render(ter, p, R, FOC, PX, PX, SUN, lit)
        g = np.isfinite(r)
        img = gaussian_filter(np.where(g, I, 0), 0.5)
        img = img / 0.16 + 0.010 * rng.normal(size=I.shape)
        import cv2

        dR = cv2.Rodrigues(np.radians(da) * rng.normal(size=3))[0]
        out.append(
            dict(
                img=np.clip(img, 0, 2).astype(np.float32),
                mask=g,
                p=p,
                R=R,
                pn=p + dp * rng.normal(size=3),
                Rn=dR @ R,
            )
        )
    return out


def orbital(ter, cell=5.0, noise=0.8, seed=0):
    k = int(cell / TRES)
    z = gaussian_filter(ter.z, k / 2.355)[k // 2 :: k, k // 2 :: k]
    z = z + noise * np.random.default_rng(seed).normal(size=z.shape)
    ax = ter.axis()[k // 2 :: k]
    return ax[: z.shape[0]], z.astype(np.float32)


def dem_grid(half=20.0, cell=0.25):
    g = np.arange(-half, half + cell / 2, cell)
    return g, *np.meshgrid(g, g)


def hazard(z, cell, foot=1.5):
    """Rover hazards: slope over a 1.5 m footprint above 18 deg, or a step above 0.30 m inside it."""
    from scipy.ndimage import maximum_filter, minimum_filter

    s = gaussian_filter(z, 0.5 / cell)
    gy, gx = np.gradient(s, cell)
    k = 2 * int(round(0.4 / cell)) + 1
    return (np.degrees(np.arctan(np.hypot(gx, gy))) > 18) | (
        maximum_filter(z, k) - minimum_filter(z, k) > 0.30
    )
