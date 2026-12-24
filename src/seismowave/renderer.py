"""Museum-grade Pillow renderer: P/S wavefields, geological contours, seismogram strips."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from seismowave.physics import SimResult, first_arrival, run_simulation
from seismowave.presets import PRESET_ORDER, PresetSpec, build_model, get_preset

DISPLAY_MODES = ("dual", "velocity", "stress")

BG = (6, 9, 18)
PANEL = (10, 15, 28)
GRID = (30, 42, 68)
TEXT = (232, 240, 255)
MUTED = (140, 160, 190)
CYAN = (60, 230, 255)
CRIMSON = (255, 70, 80)
AMBER = (255, 176, 48)
CONTOUR = (150, 170, 205)

FONT_CANDIDATES = {
    False: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
    True: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES[bold]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _resize(field: np.ndarray, w: int, h: int, smooth: bool = True) -> np.ndarray:
    im = Image.fromarray(np.asarray(field, dtype=np.float32), mode="F")
    im = im.resize((w, h), Image.Resampling.BILINEAR if smooth else Image.Resampling.NEAREST)
    return np.asarray(im, dtype=np.float32)


def _signed_curve(v: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    return np.sign(v) * np.power(np.abs(v), gamma)


def _frame_scale(arr: np.ndarray, k: int, pct: float = 99.7, floor: float = 0.10) -> float:
    """Per-frame amplitude scale, floored relative to the run maximum so late coda stays faint."""
    a = np.abs(arr)
    local = float(np.percentile(a[k], pct))
    glob = float(np.percentile(a, pct))
    return max(local, floor * glob) + 1e-30


def colorize(
    res: SimResult,
    k: int,
    w: int,
    h: int,
    mode: str = "dual",
    gain: float = 1.0,
) -> np.ndarray:
    """Return an (h, w, 3) float RGB image of snapshot ``k``."""
    layer = res.config.meta["layer"]
    base = np.zeros((res.config.nz, res.config.nx, 3), dtype=np.float32)
    base[...] = np.array([11, 16, 30], dtype=np.float32)
    # subtle geological tint: slower material = slightly warmer/lighter
    vs = res.config.vs
    slow = 1.0 - (vs - vs.min()) / max(float(vs.max() - vs.min()), 1.0)
    base += slow[..., None] * np.array([16, 12, 6], dtype=np.float32)
    base += (layer % 2)[..., None] * np.array([3, 4, 7], dtype=np.float32)
    img = np.stack([_resize(base[..., c], w, h) for c in range(3)], axis=-1)

    if mode == "velocity":
        vx = _resize(res.vx_snap[k], w, h)
        vz = _resize(res.vz_snap[k], w, h)
        speeds = np.hypot(res.vx_snap, res.vz_snap)
        scale = _frame_scale(speeds, k)
        fx = _signed_curve(np.clip(vx / scale * gain, -1, 1))
        fz = _signed_curve(np.clip(vz / scale * gain, -1, 1))
        img += np.clip(fz, 0, 1)[..., None] * np.array([255, 190, 60])
        img += np.clip(-fz, 0, 1)[..., None] * np.array([70, 110, 255])
        img += np.clip(fx, 0, 1)[..., None] * np.array([60, 230, 170]) * 0.8
        img += np.clip(-fx, 0, 1)[..., None] * np.array([230, 70, 200]) * 0.8
    elif mode == "stress":
        p = _resize(res.stress[k], w, h)
        scale = _frame_scale(res.stress, k)
        f = _signed_curve(np.clip(p / scale * gain, -1, 1))
        img += np.clip(f, 0, 1)[..., None] * np.array([255, 120, 50])
        img += np.clip(-f, 0, 1)[..., None] * np.array([50, 200, 255])
    else:
        d = _resize(res.div[k], w, h)
        q = _resize(res.curl[k], w, h)
        sd = _frame_scale(res.div, k)
        sq = _frame_scale(res.curl, k)
        fd = _signed_curve(np.clip(d / sd * gain, -1, 1), 0.5)
        fq = _signed_curve(np.clip(q / sq * gain, -1, 1), 0.5)
        ad, aq = np.abs(fd), np.abs(fq)
        # P wave: cyan (positive dilatation) / deep blue (compression)
        img += np.clip(fd, 0, 1)[..., None] * np.array([40, 235, 255]) * 1.05
        img += np.clip(-fd, 0, 1)[..., None] * np.array([30, 110, 255]) * 1.0
        # S wave: amber / crimson
        img += np.clip(fq, 0, 1)[..., None] * np.array([255, 176, 40]) * 1.05
        img += np.clip(-fq, 0, 1)[..., None] * np.array([255, 40, 70]) * 1.05
        glow = np.clip(ad + aq - 0.75, 0, 1)[..., None]
        img += glow * np.array([60, 60, 60])

    # geological boundaries as thin contour lines
    lab = _resize(layer.astype(np.float32), w, h, smooth=False)
    edge = np.zeros((h, w), dtype=bool)
    edge[:, 1:] |= np.abs(np.diff(lab, axis=1)) > 0.25
    edge[1:, :] |= np.abs(np.diff(lab, axis=0)) > 0.25
    edge_soft = edge.astype(np.float32)
    img = img * (1.0 - 0.55 * edge_soft[..., None]) + edge_soft[..., None] * np.array(CONTOUR) * 0.55
    return np.clip(img, 0, 255)


# --------------------------------------------------------------------------- analysis
@dataclass
class StationPick:
    name: str
    x_km: float
    t_p: float
    t_s: float
    pgv: float

    @property
    def sp_gap(self) -> float:
        return self.t_s - self.t_p


def _norm_env(a: np.ndarray, win: int) -> np.ndarray:
    env = np.abs(a)
    k = np.ones(max(win, 1)) / max(win, 1)
    env = np.convolve(env, k, mode="same")
    m = env.max()
    return env / m if m > 0 else env


def eikonal_times(v: np.ndarray, dx: float, sx_km: float, sz_km: float, sweeps: int = 4, stride: int = 2) -> np.ndarray:
    """First-arrival travel-time field (s) from a point source by fast sweeping on the velocity grid.

    Solves |grad T| = 1 / v with Gauss-Seidel sweeps alternating along all four diagonal directions
    (Zhao 2005).  The grid is coarsened by ``stride`` for speed; the result is returned on the coarse grid.
    """
    vc = np.ascontiguousarray(v[::stride, ::stride])
    h = dx * stride
    nz, nx = vc.shape
    f = h / vc
    i0 = sx_km * 1000.0 / dx / stride
    j0 = sz_km * 1000.0 / dx / stride
    jj, ii = np.mgrid[0:nz, 0:nx]
    big = 1e12
    T = np.hypot(ii - i0, jj - j0) * h / vc
    T[round(j0), round(i0)] = 0.0
    for _ in range(sweeps):
        for sj in (1, -1):
            rows = range(nz) if sj == 1 else range(nz - 1, -1, -1)
            for si in (1, -1):
                cols = range(nx) if si == 1 else range(nx - 1, -1, -1)
                for j in rows:
                    vert = (T[j - 1] if j > 0 else None) if sj == 1 else T[j + 1] if j < nz - 1 else None
                    Tj = T[j]
                    a = Tj.copy() if vert is None else np.minimum(vert, Tj)
                    fj = f[j]
                    prev = big
                    for i in cols:
                        ni = i + si
                        side = Tj[ni] if 0 <= ni < nx else big
                        b = min(side, prev)
                        aa = a[i]
                        fh = fj[i]
                        diff = aa - b
                        if diff >= fh or -diff >= fh:
                            t = (min(b, aa)) + fh
                        else:
                            t = 0.5 * (aa + b + np.sqrt(2.0 * fh * fh - diff * diff))
                        Tj[i] = min(Tj[i], t)
                        prev = Tj[i]
    return T


def _sample_surface(T: np.ndarray, dx: float, stride: int, x_km: float) -> float:
    xs = np.arange(T.shape[1]) * dx * stride / 1000.0
    surf = np.minimum(T[0], T[min(1, T.shape[0] - 1)])
    return float(np.interp(x_km, xs, surf))


def _pick_sources(cfg) -> list[dict]:
    """Representative rupture points (hypocentre and fault ends) with their rupture delays."""
    out = []
    for src in cfg.sources:
        dip = np.radians(src.dip_deg)
        L = src.fault_length_km
        vr_factor = max(src.rupture_fraction, 0.1)
        if L <= 0:
            pts = [(0.0, 0.0)]
        elif src.unilateral:
            pts = [(0.0, 0.0), (L, L)]
        else:
            pts = [(0.0, 0.0), (-L / 2, L / 2), (L / 2, L / 2)]
        for off, dist in pts:
            x = src.x_km + off * np.cos(dip)
            z = src.z_km + off * np.sin(dip)
            i = int(np.clip(round(x * 1000.0 / cfg.dx), 3, cfg.nx - 4))
            j = int(np.clip(round(z * 1000.0 / cfg.dx), 3, cfg.nz - 4))
            vr = max(vr_factor * float(cfg.vs[j, i]), 1.0)
            out.append({"i": i, "j": j, "f0": src.f0, "t_rup": dist * 1000.0 / vr})
    return out


def theoretical_arrivals(res: SimResult, x_km: float) -> tuple[float, float]:
    """Earliest P and S first-arrival times at a surface station (eikonal solver, all sub-sources)."""
    cfg = res.config
    key = id(res)
    cache = _EIK_CACHE.get(key)
    if cache is None:
        cache = []
        for sub in _pick_sources(cfg):
            sx, sz = sub["i"] * cfg.dx / 1000.0, sub["j"] * cfg.dx / 1000.0
            delay = sub["t_rup"] + 0.55 / sub["f0"]
            cache.append(
                (
                    delay,
                    eikonal_times(cfg.vp, cfg.dx, sx, sz),
                    eikonal_times(cfg.vs, cfg.dx, sx, sz),
                )
            )
        if len(_EIK_CACHE) > 16:
            _EIK_CACHE.clear()
        _EIK_CACHE[key] = cache
        _EIK_REFS[key] = res
    tp, ts = np.inf, np.inf
    for delay, Tp, Ts in cache:
        tp = min(tp, delay + _sample_surface(Tp, cfg.dx, 2, x_km))
        ts = min(ts, delay + _sample_surface(Ts, cfg.dx, 2, x_km))
    return float(tp), float(ts)


_EIK_CACHE: dict[int, list] = {}
_EIK_REFS: dict[int, SimResult] = {}


def pick_stations(res: SimResult) -> list[StationPick]:
    """P and S arrival times (ray-traced through the velocity model) and PGV at each station."""
    spec: PresetSpec = res.config.meta["spec"]
    picks = []
    for k, x in enumerate(res.config.stations_km):
        tp, ts = theoretical_arrivals(res, float(x))
        pgv = float(np.hypot(res.rec_vx[k], res.rec_vz[k]).max())
        picks.append(StationPick(spec.station_names[k], float(x), tp, ts, pgv))
    return picks


def observed_onset(res: SimResult, k: int, frac: float = 0.06) -> float:
    """Observed first-motion onset on the station velocity envelope."""
    env = np.hypot(res.rec_vx[k], res.rec_vz[k])
    return first_arrival(res.t_rec, env, frac=frac)


def reference_velocities(res: SimResult) -> tuple[float, float]:
    """Median Vp and Vs of the bedrock (deepest quartile) in km/s."""
    vp, vs = res.config.vp, res.config.vs
    j0 = int(vp.shape[0] * 0.6)
    return float(np.median(vp[j0:]) / 1000.0), float(np.median(vs[j0:]) / 1000.0)


def measure(res: SimResult) -> dict:
    picks = pick_stations(res)
    vp, vs = reference_velocities(res)
    far = picks[-1]
    pgvs = [p.pgv for p in picks]
    out = {
        "preset": res.config.label,
        "vp_km_s": round(vp, 3),
        "vs_km_s": round(vs, 3),
        "vp_vs_ratio": round(vp / vs, 3),
        "dt_s": res.dt,
        "steps": res.steps,
        "duration_s": float(res.t_rec[-1]),
        "stations": [
            {
                "name": p.name,
                "x_km": p.x_km,
                "t_p_s": round(p.t_p, 2),
                "t_s_s": round(p.t_s, 2),
                "sp_gap_s": round(p.sp_gap, 2),
                "pgv_rel": p.pgv / max(pgvs),
            }
            for p in picks
        ],
        "far_station_sp_lead_s": round(far.sp_gap, 2),
        "pgv_ratio_max_min": round(max(pgvs) / max(min(pgvs), 1e-30), 3),
        "finite": bool(np.isfinite(res.div).all() and np.isfinite(res.curl).all()),
    }
    spec: PresetSpec = res.config.meta["spec"]
    if spec.model == "basin":
        out["basin_amplification"] = round(picks[1].pgv / max(picks[2].pgv, 1e-30), 3)
    return out


# --------------------------------------------------------------------------- simulation cache
@lru_cache(maxsize=12)
def _simulate(preset_id: str, overrides_key: tuple, snapshots: int) -> SimResult:
    spec = get_preset(preset_id)
    cfg, _ = build_model(spec, dict(overrides_key))
    cfg.snapshots = snapshots
    return run_simulation(cfg)


def simulate(preset_id: str, overrides: dict | None = None, snapshots: int = 60) -> SimResult:
    key = tuple(sorted((k, round(float(v), 4)) for k, v in (overrides or {}).items() if v is not None))
    return _simulate(preset_id, key, snapshots)


def snapshot_index(res: SimResult, t: float) -> int:
    return int(np.clip(np.searchsorted(res.times, t), 0, len(res.times) - 1))


# --------------------------------------------------------------------------- drawing helpers
def _star(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, fill: tuple) -> None:
    pts = []
    for n in range(10):
        a = -np.pi / 2 + n * np.pi / 5
        rr = r if n % 2 == 0 else r * 0.45
        pts.append((x + rr * np.cos(a), y + rr * np.sin(a)))
    draw.polygon(pts, fill=fill, outline=(20, 10, 10))


def _triangle(draw: ImageDraw.ImageDraw, x: float, y: float, s: float, fill: tuple) -> None:
    draw.polygon([(x - s, y - 1.6 * s), (x + s, y - 1.6 * s), (x, y)], fill=fill, outline=(5, 8, 16))


def draw_wavefield(
    res: SimResult,
    k: int,
    w: int,
    h: int,
    mode: str = "dual",
    labels: bool = True,
    scale: float = 1.0,
) -> Image.Image:
    img = Image.fromarray(colorize(res, k, w, h, mode).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")
    cfg = res.config
    spec: PresetSpec = cfg.meta["spec"]
    width_km, depth_km = spec.width_km, spec.depth_km

    def px(x_km: float) -> float:
        return x_km / width_km * (w - 1)

    def pz(z_km: float) -> float:
        return z_km / depth_km * (h - 1)

    # depth / distance grid lines
    fs = max(9, int(11 * scale))
    step_x = 10 if width_km <= 60 else 20 if width_km <= 120 else 25
    for gx in np.arange(step_x, width_km, step_x):
        draw.line([(px(gx), 0), (px(gx), h)], fill=(255, 255, 255, 18))
        if labels:
            draw.text((px(gx) + 3, h - fs - 4), f"{gx:.0f}", font=font(fs), fill=(170, 185, 210, 190))
    step_z = 10 if depth_km <= 45 else 15
    for gz in np.arange(step_z, depth_km, step_z):
        draw.line([(0, pz(gz)), (w, pz(gz))], fill=(255, 255, 255, 18))
        if labels:
            draw.text((4, pz(gz) + 2), f"{gz:.0f} km", font=font(fs), fill=(170, 185, 210, 190))
    if labels:
        draw.text((w - 4, h - fs - 4), "km", font=font(fs), fill=(170, 185, 210, 190), anchor="ra")

    # free surface line
    draw.line([(0, 1), (w, 1)], fill=(210, 225, 245, 220), width=max(1, int(2 * scale)))

    # fault trace for finite ruptures
    for s in cfg.sources:
        if s.fault_length_km > 0:
            dip = np.radians(s.dip_deg)
            if s.unilateral:
                x0, z0 = s.x_km, s.z_km
                x1 = s.x_km + s.fault_length_km * np.cos(dip)
                z1 = s.z_km + s.fault_length_km * np.sin(dip)
            else:
                x0 = s.x_km - 0.5 * s.fault_length_km * np.cos(dip)
                z0 = s.z_km - 0.5 * s.fault_length_km * np.sin(dip)
                x1 = s.x_km + 0.5 * s.fault_length_km * np.cos(dip)
                z1 = s.z_km + 0.5 * s.fault_length_km * np.sin(dip)
            draw.line([(px(x0), pz(z0)), (px(x1), pz(z1))], fill=(255, 240, 200, 200), width=max(1, int(2 * scale)))
        _star(draw, px(s.x_km), pz(s.z_km), 6 * scale, (255, 235, 120, 255))

    for n, x in enumerate(cfg.stations_km):
        _triangle(draw, px(x), 2, 6 * scale, (255, 255, 255, 240))
        if labels:
            name = spec.station_names[n]
            anchor = "ma"
            xx = px(x)
            if xx < 40 * scale:
                anchor = "la"
            elif xx > w - 40 * scale:
                anchor = "ra"
            draw.text((xx, 4 + 10 * scale), name, font=font(fs, True), fill=(240, 245, 255, 235), anchor=anchor)
    return img


def draw_seismograms(
    img: Image.Image,
    res: SimResult,
    box: tuple[int, int, int, int],
    t_now: float,
    picks: list[StationPick],
    scale: float = 1.0,
) -> None:
    """Three-station strip: vertical velocity traces with P / S picks and a time cursor."""
    draw = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=PANEL + (255,))
    n = len(picks)
    rowh = (y1 - y0) / n
    lab_w = int(92 * scale)
    tx0, tx1 = x0 + lab_w, x1 - int(112 * scale)
    t_end = float(res.t_rec[-1])
    fs = max(8, int(10 * scale))

    def tx(t: float) -> float:
        return tx0 + (tx1 - tx0) * t / t_end

    for k, p in enumerate(picks):
        cy = y0 + rowh * (k + 0.5)
        amp = rowh * 0.42
        tr = res.rec_vz[k]
        m = np.abs(tr).max() + 1e-30
        draw.line([(tx0, cy), (tx1, cy)], fill=(60, 75, 105, 255))
        xs = np.linspace(tx0, tx1, int(tx1 - tx0))
        ts = (xs - tx0) / (tx1 - tx0) * t_end
        ys = cy - np.interp(ts, res.t_rec, tr) / m * amp
        pts = list(zip(xs.tolist(), ys.tolist(), strict=True))
        draw.line(pts, fill=(215, 228, 250, 255), width=1)
        # played portion highlight
        cut = tx(min(t_now, t_end))
        played = [(a, b) for a, b in pts if a <= cut]
        if len(played) > 1:
            draw.line(played, fill=(120, 240, 255, 255), width=1)
        for tp, col, lab in ((p.t_p, CYAN, "P"), (p.t_s, CRIMSON, "S")):
            if np.isfinite(tp):
                xx = tx(tp)
                draw.line([(xx, cy - amp - 1), (xx, cy + amp + 1)], fill=col + (230,))
                draw.text((xx + 2, cy - amp - fs - 1), lab, font=font(fs, True), fill=col + (255,))
        draw.text((x0 + 6, cy), p.name, font=font(fs, True), fill=TEXT, anchor="lm")
        draw.text(
            (x1 - 6, cy - fs * 0.6),
            f"S-P {p.sp_gap:4.1f} s",
            font=font(fs, True),
            fill=AMBER,
            anchor="rm",
        )
        draw.text(
            (x1 - 6, cy + fs * 0.7),
            f"PGV {p.pgv / max(q.pgv for q in picks) * 100:3.0f}%",
            font=font(fs),
            fill=MUTED,
            anchor="rm",
        )
    draw.line([(tx(min(t_now, t_end)), y0 + 2), (tx(min(t_now, t_end)), y1 - 2)], fill=(255, 255, 255, 150))
    for tt in np.arange(0, t_end + 0.1, 5.0 if t_end > 14 else 2.0):
        draw.line([(tx(tt), y1 - 4), (tx(tt), y1 - 1)], fill=MUTED + (255,))


def _hud_items(res: SimResult, picks: list[StationPick], t_now: float) -> list[tuple[str, str, tuple]]:
    vp, vs = reference_velocities(res)
    far = picks[-1]
    pgv_max = max(p.pgv for p in picks)
    items = [
        ("t", f"{t_now:5.1f} s", TEXT),
        ("Vp", f"{vp:.2f} km/s", CYAN),
        ("Vs", f"{vs:.2f} km/s", CRIMSON),
        ("PGV", f"{pgv_max * 1e9:.2f}", AMBER),
    ]
    if t_now < far.t_p:
        items.append(("EEW", "waiting for P", MUTED))
    elif t_now < far.t_s:
        items.append((f"EEW {far.name.split()[0]}", f"S in {far.t_s - t_now:4.1f} s", AMBER))
    else:
        items.append(("S-P lead", f"{far.sp_gap:4.1f} s", AMBER))
    return items


def render_panel(
    preset_id: str,
    t: float | None = None,
    width: int = 960,
    height: int = 540,
    mode: str = "dual",
    overrides: dict | None = None,
    snapshots: int = 60,
    title: bool = True,
) -> Image.Image:
    """Render one full panel: header HUD, wavefield and 3-station seismogram strip."""
    res = simulate(preset_id, overrides, snapshots)
    spec = get_preset(preset_id)
    if t is None:
        t = spec.sheet_time_s
    k = snapshot_index(res, t)
    t_now = float(res.times[k])
    picks = pick_stations(res)
    scale = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    head = int((52 if width < 800 else 36) * scale)
    strip = int(118 * scale)
    if title:
        two = width < 800
        tf = font(int(15 * scale), True)
        ty = int(14 * scale) if two else head // 2
        draw.text((int(10 * scale), ty), spec.title.upper(), font=tf, fill=TEXT, anchor="lm")
        x = int(10 * scale) if two else int(10 * scale) + int(draw.textlength(spec.title.upper(), font=tf)) + int(14 * scale)
        hy = int(38 * scale) if two else head // 2
        for key, val, col in _hud_items(res, picks, t_now):
            s_ = f"{key} {val}"
            fnt = font(int(12 * scale), True)
            wdt = draw.textlength(s_, font=fnt) + int(12 * scale)
            if x + wdt > width - 4:
                break
            draw.rounded_rectangle(
                [x, hy - int(11 * scale), x + wdt, hy + int(11 * scale)], radius=4, fill=(18, 26, 46)
            )
            draw.text((x + int(6 * scale), hy), s_, font=fnt, fill=col, anchor="lm")
            x += wdt + int(6 * scale)
    field_h = height - (head if title else 0) - strip
    field = draw_wavefield(res, k, width, field_h, mode=mode, scale=scale)
    img.paste(field, (0, head if title else 0))
    draw_seismograms(img, res, (0, height - strip, width - 1, height - 1), t_now, picks, scale)
    # legend (top-right corner of the wavefield)
    if mode == "dual":
        top0 = head if title else 0
        lw, lh = int(176 * scale), int(20 * scale)
        lx = width - lw - int(6 * scale)
        ly = top0 + field_h - lh - int(8 * scale)
        lx = int(58 * scale)
        d2 = ImageDraw.Draw(img, "RGBA")
        d2.rectangle([lx, ly, lx + lw, ly + lh], fill=(6, 9, 18, 190))
        bx = lx + int(6 * scale)
        bs = int(10 * scale)
        cy = ly + lh // 2
        d2.rectangle([bx, cy - bs // 2, bx + bs, cy + bs // 2], fill=CYAN)
        d2.text((bx + bs + int(5 * scale), cy), "P  div v", font=font(int(11 * scale), True), fill=CYAN, anchor="lm")
        bx2 = bx + int(84 * scale)
        d2.rectangle([bx2, cy - bs // 2, bx2 + bs, cy + bs // 2], fill=CRIMSON)
        d2.text((bx2 + bs + int(5 * scale), cy), "S  curl v", font=font(int(11 * scale), True), fill=(255, 120, 90), anchor="lm")
    return img


def render_proof_sheet(width: int = 1920, height: int = 1140) -> Image.Image:
    """3x2 comparison sheet of all six presets."""
    sheet = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(sheet)
    top = int(height * 0.052)
    draw.text((18, top // 2), "SEISMOWAVE", font=font(int(top * 0.5), True), fill=TEXT, anchor="lm")
    draw.text(
        (18 + int(top * 4.3), top // 2 + 2),
        "2D Virieux staggered-grid elastic FDTD  |  P = div v (cyan)   S = curl v (crimson)   free surface z = 0",
        font=font(int(top * 0.3)),
        fill=MUTED,
        anchor="lm",
    )
    gap = 10
    pw = (width - gap * 4) // 3
    ph = (height - top - gap * 3) // 2
    for n, pid in enumerate(PRESET_ORDER):
        panel = render_panel(pid, width=pw, height=ph)
        cx = gap + (n % 3) * (pw + gap)
        cy = top + gap + (n // 3) * (ph + gap)
        sheet.paste(panel, (cx, cy))
        draw.rectangle([cx, cy, cx + pw - 1, cy + ph - 1], outline=GRID)
    return sheet


def render_demo_gif(
    out: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    presets: tuple[str, ...] = ("early-warning-race", "basin-amplification"),
    frames_per_preset: int = 40,
) -> Path:
    """Animated GIF of live P/S propagation (early-warning race) and basin resonance."""
    frames: list[Image.Image] = []
    for pid in presets:
        res = simulate(pid, None, 60)
        idx = np.linspace(0, len(res.times) - 1, frames_per_preset).astype(int)
        for k in idx:
            panel = render_panel(pid, t=float(res.times[k]), width=width * 2, height=height * 2)
            frames.append(panel.resize((width, height), Image.Resampling.LANCZOS))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(
        path,
        save_all=True,
        append_images=pal[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return path
