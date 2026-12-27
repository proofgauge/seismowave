"""2D P-SV elastodynamic core: Virieux (1986) staggered-grid velocity-stress FDTD.

Coordinates: x horizontal, z depth positive downward, free surface at the top (z = 0).
Staggering (Virieux 1986):
  * ``sxx``, ``szz`` at cell centres (i, j)
  * ``sxz`` at (i+1/2, j+1/2)
  * ``vx`` at (i+1/2, j)
  * ``vz`` at (i, j+1/2)
Stresses live at integer time steps, velocities at half steps (leap-frog, 2nd order in time
and space).  Sides and bottom use quadratic Cerjan et al. (1985) sponge layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SQRT2 = float(np.sqrt(2.0))


def ricker(t: np.ndarray | float, f0: float, t0: float | None = None) -> np.ndarray:
    """Ricker wavelet (second derivative of a Gaussian) with peak frequency ``f0``."""
    delay = 1.2 / f0 if t0 is None else t0
    a = (np.pi * f0 * (np.asarray(t, dtype=float) - delay)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def cfl_limit(dx: float, vp_max: float) -> float:
    """Largest stable time step for 2nd-order Virieux FDTD on a square grid."""
    return dx / (vp_max * SQRT2)


def _harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    safe = np.where(s > 0.0, s, 1.0)
    return np.where(s > 0.0, 2.0 * a * b / safe, 0.0)


def _shift(a: np.ndarray, axis: int, offset: int) -> np.ndarray:
    """Neighbour shifted by ``offset`` (+1 = next index), edge-replicated."""
    out = np.empty_like(a)
    src: list[slice] = [slice(None)] * a.ndim
    dst: list[slice] = [slice(None)] * a.ndim
    e_dst: list[slice] = [slice(None)] * a.ndim
    e_src: list[slice] = [slice(None)] * a.ndim
    if offset > 0:
        src[axis], dst[axis] = slice(offset, None), slice(None, -offset)
        e_dst[axis], e_src[axis] = slice(-offset, None), slice(-1, None)
    else:
        k = -offset
        src[axis], dst[axis] = slice(None, -k), slice(k, None)
        e_dst[axis], e_src[axis] = slice(None, k), slice(None, 1)
    out[tuple(dst)] = a[tuple(src)]
    out[tuple(e_dst)] = a[tuple(e_src)]
    return out


@dataclass
class Source:
    """Seismic source: moment-tensor point source(s), optionally spread along a finite fault."""

    x_km: float
    z_km: float
    kind: str = "dc"  # "dc" (double couple) or "iso" (explosion)
    dip_deg: float = 90.0
    f0: float = 1.2
    fault_length_km: float = 0.0
    rupture_fraction: float = 0.8  # rupture speed / local Vs
    unilateral: bool = True  # rupture starts at hypocentre and propagates down-dip / +x


@dataclass
class SimConfig:
    """Grid, medium and recording setup for one simulation."""

    vp: np.ndarray  # (nz, nx) m/s, indexed [j, i]
    vs: np.ndarray
    rho: np.ndarray
    dx: float  # m
    sources: list[Source]
    stations_km: list[float]
    duration_s: float
    snapshots: int = 60
    sponge_cells: int = 28
    sponge_strength: float = 0.25
    courant: float = 0.6
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def nz(self) -> int:
        return int(self.vp.shape[0])

    @property
    def nx(self) -> int:
        return int(self.vp.shape[1])


@dataclass
class SimResult:
    """Recorded wavefield snapshots and seismograms."""

    times: np.ndarray  # snapshot times (s)
    div: np.ndarray  # (n, nz, nx) dilatation -> P waves
    curl: np.ndarray  # (n, nz, nx) rotation -> S waves
    vx_snap: np.ndarray
    vz_snap: np.ndarray
    stress: np.ndarray  # mean normal stress -(sxx+szz)/2
    t_rec: np.ndarray
    rec_vx: np.ndarray  # (nstation, nt)
    rec_vz: np.ndarray
    rec_div: np.ndarray  # dilatation just beneath each station (P phases)
    rec_curl: np.ndarray  # rotation just beneath each station (S phases)
    dt: float
    dx: float
    steps: int
    config: SimConfig
    # Keep derived fields with their owner. Evicting a simulation releases the arrays.
    arrival_fields: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)


class ElasticSolver:
    """Virieux staggered-grid solver holding the five field arrays."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        fields = cfg.vp, cfg.vs, cfg.rho
        if any(np.iscomplexobj(f) or np.ndim(f) != 2 or f.shape != cfg.vp.shape for f in fields):
            raise ValueError("Use matching real 2D arrays for Vp, Vs and density")
        nz, nx = cfg.nz, cfg.nx
        if min(nz, nx) < 7:
            raise ValueError("Use at least seven cells per axis for the source stencil")
        # Promote before squaring or multiplying. Integer velocity and density
        # arrays can otherwise overflow even for ordinary teaching examples.
        vp, vs, rho = (np.asarray(f, dtype=np.float64) for f in fields)
        if (any(not np.isfinite(f).all() for f in (vp, vs, rho))
                or np.any(vs < 0) or np.any(vp <= vs) or np.any(rho <= 0)):
            raise ValueError("Require finite Vp > Vs >= 0 and positive density")
        if not all(0 < value < np.inf for value in (cfg.dx, cfg.courant, cfg.duration_s)):
            raise ValueError("Use positive finite spacing, Courant factor and duration")
        if any(not 0 < src.f0 < np.inf for src in cfg.sources):
            raise ValueError("Source frequency must be positive and finite")
        if any(not 0 <= x <= (nx - 1) * cfg.dx / 1000 for x in cfg.stations_km):
            raise ValueError("Station lies outside the recording grid")
        self.mu = rho * vs**2
        self.lam = rho * vp**2 - 2.0 * self.mu
        self.lam2mu = self.lam + 2.0 * self.mu

        b = 1.0 / rho
        self.bx = 0.5 * (b + _shift(b, 1, +1))
        self.bz = 0.5 * (b + _shift(b, 0, +1))
        m_r = _shift(self.mu, 1, +1)
        m_d = _shift(self.mu, 0, +1)
        m_rd = _shift(m_r, 0, +1)
        self.mu_xz = _harmonic(_harmonic(self.mu, m_r), _harmonic(m_d, m_rd))

        self.vx = np.zeros((nz, nx))
        self.vz = np.zeros((nz, nx))
        self.sxx = np.zeros((nz, nx))
        self.szz = np.zeros((nz, nx))
        self.sxz = np.zeros((nz, nx))

        self.vp_max = float(vp.max())
        # The requested Courant step is an upper bound. A uniform, slightly
        # shorter step lands exactly on the end of the recording window.
        dt_limit = cfg.courant * cfl_limit(cfg.dx, self.vp_max)
        self.steps = max(1, int(np.ceil(cfg.duration_s / dt_limit)))
        self.dt = cfg.duration_s / self.steps
        self.sponge = self._build_sponge()
        self.sub_sources = self.build_sources(cfg)

        # Bound temporary storage by splitting each independent update into
        # row bands. A compact view also serves the staggered horizontal grid.
        rows = max(1, min(nz - 1, 24576 // nx))
        self._work = np.empty((4, rows, nx))
        self._narrow = [
            plane.ravel()[: rows * (nx - 1)].reshape(rows, nx - 1)
            for plane in self._work[:3]
        ]

    def _build_sponge(self) -> np.ndarray:
        cfg = self.cfg
        nz, nx, n = cfg.nz, cfg.nx, cfg.sponge_cells
        ii = np.arange(nx)[None, :]
        jj = np.arange(nz)[:, None]
        d_side = np.minimum(ii, nx - 1 - ii) * np.ones((nz, 1))
        d_bot = (nz - 1 - jj) * np.ones((1, nx))
        d = np.minimum(d_side, d_bot)
        frac = np.clip((n - d) / max(n, 1), 0.0, 1.0)
        return np.exp(-cfg.sponge_strength * frac**2)

    @staticmethod
    def build_sources(cfg: SimConfig) -> list[dict]:
        """Use identical source locations and rupture delays in both solvers."""
        out: list[dict] = []
        for src in cfg.sources:
            dip = np.radians(src.dip_deg)
            n_sub = 1 if src.fault_length_km <= 0 else max(3, round(src.fault_length_km))
            if n_sub == 1:
                offsets = [0.0]
            elif src.unilateral:
                offsets = list(np.linspace(0.0, src.fault_length_km, n_sub))
            else:
                offsets = list(np.linspace(-src.fault_length_km / 2, src.fault_length_km / 2, n_sub))
            if src.kind == "iso":
                mxx, mzz, mxz = 1.0, 1.0, 0.0
            else:
                mxx = float(-np.sin(2.0 * dip))
                mzz = float(np.sin(2.0 * dip))
                mxz = float(-np.cos(2.0 * dip))
            for off in offsets:
                x = src.x_km + off * np.cos(dip)
                z = src.z_km + off * np.sin(dip)
                i = int(np.clip(round(x * 1000.0 / cfg.dx), 3, cfg.nx - 4))
                j = int(np.clip(round(z * 1000.0 / cfg.dx), 3, cfg.nz - 4))
                vr = max(src.rupture_fraction * float(cfg.vs[j, i]), 1.0)
                out.append(
                    {
                        "i": i,
                        "j": j,
                        "mxx": mxx,
                        "mzz": mzz,
                        "mxz": mxz,
                        "f0": src.f0,
                        "t_rup": abs(off) * 1000.0 / vr,
                        "amp": 1.0 / n_sub,
                    }
                )
        return out

    def _gaussian_patch(self, i: int, j: int, radius: int = 3) -> tuple[slice, slice, np.ndarray]:
        cfg = self.cfg
        js = slice(max(j - radius, 0), min(j + radius + 1, cfg.nz))
        is_ = slice(max(i - radius, 1), min(i + radius + 1, cfg.nx - 1))
        jj, ii = np.mgrid[js, is_]
        w = np.exp(-((ii - i) ** 2 + (jj - j) ** 2) / (2.0 * 1.2**2))
        w /= w.sum()
        return js, is_, w

    def step(self, t: float) -> None:
        dx, dt = self.cfg.dx, self.dt
        vx, vz, sxx, szz, sxz = self.vx, self.vz, self.sxx, self.szz, self.sxz
        c = dt / dx

        # Velocity update. Keep the free surface separate for its odd image.
        first = (sxx[0, 1:] - sxx[0, :-1]) + 2.0 * sxz[0, :-1]
        vx[0, :-1] += c * self.bx[0, :-1] * first
        rows = self._work.shape[1]
        nz = vx.shape[0]
        for start in range(1, nz, rows):
            stop = min(nz, start + rows)
            below = slice(start, stop)
            above = slice(start - 1, stop - 1)
            a, b, factor = (band[: stop - start] for band in self._narrow)
            np.subtract(sxx[below, 1:], sxx[below, :-1], out=a)
            np.subtract(sxz[below, :-1], sxz[above, :-1], out=b)
            a += b
            np.multiply(c, self.bx[below, :-1], out=factor)
            np.multiply(factor, a, out=a)
            vx[below, :-1] += a

            np.subtract(sxz[above, 1:], sxz[above, :-1], out=a)
            np.subtract(szz[below, 1:], szz[above, 1:], out=b)
            a += b
            np.multiply(c, self.bz[above, 1:], out=factor)
            np.multiply(factor, a, out=a)
            vz[above, 1:] += a

        # Complete both velocity fields before updating any stress.
        for start in range(1, nz, rows):
            stop = min(nz, start + rows)
            below = slice(start, stop)
            above = slice(start - 1, stop - 1)
            p, q, dvx_dx, dvz_dz = self._work[:, : stop - start]
            dvx_dx[:, 0] = 0.0
            np.subtract(vx[below, 1:], vx[below, :-1], out=dvx_dx[:, 1:])
            np.subtract(vz[below], vz[above], out=dvz_dz)
            for stress, x_factor, z_factor in (
                (sxx, self.lam2mu, self.lam), (szz, self.lam, self.lam2mu)
            ):
                np.multiply(x_factor[below], dvx_dx, out=p)
                np.multiply(z_factor[below], dvz_dz, out=q)
                p += q
                np.multiply(c, p, out=p)
                stress[below] += p

            a, b, factor = (band[: stop - start] for band in self._narrow)
            np.subtract(vx[below, :-1], vx[above, :-1], out=a)
            np.subtract(vz[above, 1:], vz[above, :-1], out=b)
            a += b
            np.multiply(c, self.mu_xz[above, :-1], out=factor)
            np.multiply(factor, a, out=a)
            sxz[above, :-1] += a

        # free surface szz = 0  =>  d(sxx)/dt = 4 mu (lam + mu) / (lam + 2 mu) * dvx/dx
        surf = 4.0 * self.mu[0] * (self.lam[0] + self.mu[0]) / self.lam2mu[0]
        dvx = self._work[0, 0]
        dvx[0] = 0.0
        np.subtract(vx[0, 1:], vx[0, :-1], out=dvx[1:])
        sxx[0] += c * surf * dvx
        szz[0] = 0.0

        t_new = t + dt
        for s in self.sub_sources:
            amp = s["amp"] * float(ricker(t_new - s["t_rup"], s["f0"]))
            if abs(amp) < 1e-12:
                continue
            js, is_, w = self._gaussian_patch(s["i"], s["j"])
            sxx[js, is_] -= amp * s["mxx"] * w
            szz[js, is_] -= amp * s["mzz"] * w
            sxz[js, is_] -= amp * s["mxz"] * w

        sp = self.sponge
        vx *= sp
        vz *= sp
        sxx *= sp
        szz *= sp
        sxz *= sp

    def divergence(self) -> np.ndarray:
        """Dilatation div(v) at cell centres (the compressional P-wave field)."""
        vx, vz, dx = self.vx, self.vz, self.cfg.dx
        dvx_dx = np.zeros_like(vx)
        dvx_dx[:, 1:] = vx[:, 1:] - vx[:, :-1]
        dvz_dz = np.zeros_like(vz)
        dvz_dz[1:, :] = vz[1:, :] - vz[:-1, :]
        dvz_dz[0, :] = -self.lam[0] / self.lam2mu[0] * dvx_dx[0, :]
        return (dvx_dx + dvz_dz) / dx

    def curl(self) -> np.ndarray:
        """Rotation dvx/dz - dvz/dx averaged onto cell centres (the shear S-wave field)."""
        vx, vz, dx = self.vx, self.vz, self.cfg.dx
        rot = np.zeros_like(vx)
        rot[:-1, :-1] = ((vx[1:, :-1] - vx[:-1, :-1]) - (vz[:-1, 1:] - vz[:-1, :-1])) / dx
        r0 = _shift(rot, 0, -1)
        return 0.25 * (rot + r0 + _shift(rot, 1, -1) + _shift(r0, 1, -1))


def run_simulation(cfg: SimConfig) -> SimResult:
    """Integrate the elastic wave equation, recording snapshots and station traces."""
    solver = ElasticSolver(cfg)
    dt, dx = solver.dt, cfg.dx
    steps = solver.steps
    if not isinstance(cfg.snapshots, (int, np.integer)) or cfg.snapshots < 1:
        raise ValueError("Use a positive integer snapshot count")
    count = min(steps + 1, cfg.snapshots)
    snap_steps = np.array([steps]) if count == 1 else np.rint(np.linspace(0, steps, count)).astype(int)
    t_rec = np.linspace(0, cfg.duration_s, steps + 1)

    st_i = [int(np.clip(round(x * 1000.0 / dx), 1, cfg.nx - 2)) for x in cfg.stations_km]
    rec_vx = np.zeros((len(st_i), steps + 1))
    rec_vz = np.zeros((len(st_i), steps + 1))
    rec_div = np.zeros((len(st_i), steps + 1))
    rec_curl = np.zeros((len(st_i), steps + 1))
    j_st = min(cfg.nz - 2, max(2, round(800.0 / dx)))
    # Allocate each requested field once. Building a second stacked copy
    # of every field at return used to double the recording memory.
    shape = (count, cfg.nz, cfg.nx)
    divs, curls, vxs, vzs, pres = (np.empty(shape, dtype=np.float32) for _ in range(5))

    def record(n: int) -> None:
        for k, i in enumerate(st_i):
            rec_vx[k, n] = 0.5 * (solver.vx[0, i] + solver.vx[0, i - 1])
            rec_vz[k, n] = solver.vz[0, i]
            # Match divergence() and the four-corner curl() stencil at the
            # station instead of copying every odd sample from its predecessor.
            vx, vz = solver.vx, solver.vz
            j = j_st
            rec_div[k, n] = (vx[j, i] - vx[j, i - 1] + vz[j, i] - vz[j - 1, i]) / dx
            rec_curl[k, n] = sum(
                vx[y + 1, x] - vx[y, x] - vz[y, x + 1] + vz[y, x]
                for y in (j - 1, j) for x in (i - 1, i)
            ) / (4 * dx)

    k = 0
    for n in range(steps + 1):
        if n:
            solver.step((n - 1) * dt)
            record(n)
        if n == snap_steps[k]:
            divs[k] = solver.divergence()
            curls[k] = solver.curl()
            vxs[k] = solver.vx
            vzs[k] = solver.vz
            pres[k] = -0.5 * (solver.sxx + solver.szz)
            k += 1

    return SimResult(
        times=t_rec[snap_steps],
        div=divs,
        curl=curls,
        vx_snap=vxs,
        vz_snap=vzs,
        stress=pres,
        t_rec=t_rec,
        rec_vx=rec_vx,
        rec_vz=rec_vz,
        rec_div=rec_div,
        rec_curl=rec_curl,
        dt=dt,
        dx=dx,
        steps=steps,
        config=cfg,
    )


def first_arrival(t: np.ndarray, trace: np.ndarray, frac: float = 0.04, start: float = 0.0) -> float:
    """First time the trace envelope exceeds ``frac`` of its peak (after ``start``)."""
    env = np.abs(trace)
    peak = float(env.max())
    if peak <= 0:
        return float("nan")
    idx = np.nonzero((env >= frac * peak) & (t >= start))[0]
    return float(t[idx[0]]) if idx.size else float("nan")
