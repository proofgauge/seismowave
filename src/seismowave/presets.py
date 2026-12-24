"""Declarative geological presets and velocity-model builders for seismowave."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from seismowave.physics import SimConfig, Source

# Material velocities in km/s: (Vp, Vs). Density from Gardner's rule rho = 1.74 Vp^0.25 (g/cm^3).
MATERIALS: dict[str, tuple[float, float]] = {
    "soft-sediment": (1.7, 0.55),
    "sediment": (2.4, 1.1),
    "upper-crust": (5.6, 3.2),
    "crust": (6.2, 3.6),
    "lower-crust": (6.8, 3.9),
    "mantle": (8.1, 4.6),
    "slab": (8.6, 4.9),
    "oceanic-crust": (6.6, 3.8),
    "magma": (3.0, 1.1),
    "volcanic-edifice": (3.4, 1.8),
}


def gardner_density(vp_kms: np.ndarray) -> np.ndarray:
    """Gardner et al. (1974) density-velocity relation, returned in kg/m^3."""
    return 1740.0 * np.power(np.maximum(vp_kms, 0.1), 0.25)


@dataclass(frozen=True)
class PresetSpec:
    """Declarative description of one geological scenario."""

    preset_id: str
    title: str
    subtitle: str
    width_km: float
    depth_km: float
    dx_m: float
    duration_s: float
    model: str
    sources: tuple[Source, ...]
    stations_km: tuple[float, ...]
    station_names: tuple[str, ...]
    sheet_time_s: float
    params: dict = field(default_factory=dict)


PRESETS: dict[str, PresetSpec] = {
    "basin-amplification": PresetSpec(
        preset_id="basin-amplification",
        title="Kanto-Style Sedimentary Basin",
        subtitle="Soft Vs bowl traps & amplifies S and surface waves",
        width_km=60.0,
        depth_km=30.0,
        dx_m=100.0,
        duration_s=26.0,
        model="basin",
        sources=(Source(x_km=14.0, z_km=14.0, kind="dc", dip_deg=60.0, f0=0.7),),
        stations_km=(8.0, 36.0, 55.0),
        station_names=("BEDROCK W", "BASIN", "BEDROCK E"),
        sheet_time_s=19.0,
        params={"basin_vs": 0.55, "basin_half_width_km": 14.0, "basin_depth_km": 4.0, "basin_center_km": 36.0},
    ),
    "subduction-megathrust": PresetSpec(
        preset_id="subduction-megathrust",
        title="Subduction Megathrust",
        subtitle="Oceanic slab diving under continent, dipping double-couple rupture",
        width_km=120.0,
        depth_km=60.0,
        dx_m=200.0,
        duration_s=24.0,
        model="subduction",
        sources=(
            Source(x_km=52.0, z_km=24.0, kind="dc", dip_deg=18.0, f0=0.6, fault_length_km=22.0, unilateral=False),
        ),
        stations_km=(30.0, 62.0, 95.0),
        station_names=("INLAND", "COAST", "OFFSHORE"),
        sheet_time_s=12.0,
        params={"slab_dip_deg": 18.0, "trench_km": 88.0},
    ),
    "strike-slip-rupture": PresetSpec(
        preset_id="strike-slip-rupture",
        title="Crustal Fault Rupture",
        subtitle="Propagating rupture front & forward-directivity pulse",
        width_km=60.0,
        depth_km=30.0,
        dx_m=100.0,
        duration_s=15.0,
        model="strike-slip",
        sources=(
            Source(x_km=17.0, z_km=9.0, kind="dc", dip_deg=12.0, f0=1.0, fault_length_km=20.0, rupture_fraction=0.85),
        ),
        stations_km=(10.0, 30.0, 48.0),
        station_names=("BACKWARD", "EPICENTRE", "FORWARD"),
        sheet_time_s=7.5,
    ),
    "volcanic-magma-chamber": PresetSpec(
        preset_id="volcanic-magma-chamber",
        title="Volcanic Magma Chamber",
        subtitle="Molten low-velocity body scatters P and shadows S waves",
        width_km=40.0,
        depth_km=22.0,
        dx_m=80.0,
        duration_s=13.0,
        model="volcano",
        sources=(Source(x_km=7.0, z_km=9.0, kind="dc", dip_deg=45.0, f0=1.6),),
        stations_km=(12.0, 21.0, 34.0),
        station_names=("WEST FLANK", "SUMMIT", "EAST SHADOW"),
        sheet_time_s=6.5,
        params={"chamber_x_km": 21.0, "chamber_z_km": 7.0, "chamber_rx_km": 4.2, "chamber_rz_km": 2.8},
    ),
    "layered-moho": PresetSpec(
        preset_id="layered-moho",
        title="Crust-Mantle Moho Discontinuity",
        subtitle="Head-wave refraction Pn and wide-angle reflection PmP",
        width_km=150.0,
        depth_km=60.0,
        dx_m=200.0,
        duration_s=26.0,
        model="moho",
        sources=(Source(x_km=18.0, z_km=2.0, kind="iso", f0=1.0),),
        stations_km=(60.0, 100.0, 132.0),
        station_names=("NEAR", "CROSSOVER", "FAR"),
        sheet_time_s=15.0,
        params={"moho_km": 30.0},
    ),
    "early-warning-race": PresetSpec(
        preset_id="early-warning-race",
        title="Earthquake Early-Warning Race",
        subtitle="Fast cyan P-wave outruns the damaging crimson S-wave",
        width_km=90.0,
        depth_km=45.0,
        dx_m=150.0,
        duration_s=24.0,
        model="uniform",
        sources=(Source(x_km=12.0, z_km=12.0, kind="dc", dip_deg=90.0, f0=0.9),),
        stations_km=(32.0, 52.0, 74.0),
        station_names=("ST-1 NEAR", "ST-2 MID", "ST-3 FAR"),
        sheet_time_s=10.5,
    ),
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS)


def list_presets() -> list[PresetSpec]:
    return [PRESETS[k] for k in PRESET_ORDER]


def get_preset(preset_id: str) -> PresetSpec:
    if preset_id not in PRESETS:
        raise KeyError(f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}")
    return PRESETS[preset_id]


def build_model(spec: PresetSpec, overrides: dict | None = None) -> tuple[SimConfig, np.ndarray]:
    """Build velocity grids and a SimConfig for ``spec`` with optional studio overrides.

    Overrides: ``depth`` (hypocentre km), ``dip`` (fault dip deg), ``basin_vs`` (km/s), ``freq`` (Hz).
    Returns the config and an integer layer-id grid used for drawing geological contours.
    """
    ov = overrides or {}
    nx = round(spec.width_km * 1000.0 / spec.dx_m) + 1
    nz = round(spec.depth_km * 1000.0 / spec.dx_m) + 1
    x = np.linspace(0.0, spec.width_km, nx)[None, :]
    z = np.linspace(0.0, spec.depth_km, nz)[:, None] + 0.0 * x
    vp = np.zeros((nz, nx))
    vs = np.zeros((nz, nx))
    layer = np.zeros((nz, nx), dtype=np.int16)
    p = spec.params

    if spec.model == "basin":
        vp[:] = 6.0
        vs[:] = 3.45
        layer[:] = 0
        shallow = z < 1.0
        vp[shallow] = 3.2
        vs[shallow] = 1.7
        layer[shallow] = 1
        cx, hw, bd = p["basin_center_km"], p["basin_half_width_km"], p["basin_depth_km"]
        soft_vs = float(np.clip(ov.get("basin_vs", p["basin_vs"]), 0.3, 1.6))
        u = (x - cx) / hw
        base = bd * np.sqrt(np.clip(1.0 - u**2, 0.0, None))
        bowl = (np.abs(u) < 1.0) & (z < base)
        vp[bowl] = 1.6 + 1.2 * soft_vs
        vs[bowl] = soft_vs
        layer[bowl] = 2
        mid = (np.abs(u) < 1.25) & (z < base + 1.6) & ~bowl & (z >= 1.0)
        vp[mid] = 3.4
        vs[mid] = 1.8
        layer[mid] = 3
    elif spec.model == "subduction":
        dip = np.radians(p["slab_dip_deg"])
        trench = p["trench_km"]
        slab_top = 3.0 + np.clip(trench - x, 0.0, None) * np.tan(dip) + 0.0 * z
        ocean = (x >= trench) & (z >= -1.0)
        vp[:] = 7.9
        vs[:] = 4.45
        layer[:] = 4
        cont = (~ocean) & (z < 32.0)
        vp[cont] = 6.3
        vs[cont] = 3.6
        layer[cont] = 1
        upper = (~ocean) & (z < 12.0)
        vp[upper] = 5.6
        vs[upper] = 3.2
        layer[upper] = 2
        ocrust = ocean & (z < 4.0)
        vp[ocrust] = 6.6
        vs[ocrust] = 3.8
        layer[ocrust] = 3
        in_slab = (x < trench + 6.0) & (z >= slab_top) & (z < slab_top + 9.0)
        vp[in_slab] = 8.6
        vs[in_slab] = 4.9
        layer[in_slab] = 5
        slab_crust = in_slab & (z < slab_top + 2.0)
        vp[slab_crust] = 7.0
        vs[slab_crust] = 4.0
        layer[slab_crust] = 6
    elif spec.model == "strike-slip":
        vp[:] = 6.2
        vs[:] = 3.6
        layer[:] = 2
        top = z < 3.0 + 0.6 * np.sin(x / 5.0)
        vp[top] = 4.2
        vs[top] = 2.3
        layer[top] = 1
        deep = z > 20.0
        vp[deep] = 6.8
        vs[deep] = 3.9
        layer[deep] = 3
    elif spec.model == "volcano":
        vp[:] = 5.8
        vs[:] = 3.35
        layer[:] = 1
        cone = np.clip(1.0 - np.abs(x - p["chamber_x_km"]) / 9.0, 0.0, None) * 2.2
        ed = z < cone
        vp[ed] = 3.4
        vs[ed] = 1.8
        layer[ed] = 2
        e = ((x - p["chamber_x_km"]) / p["chamber_rx_km"]) ** 2 + ((z - p["chamber_z_km"]) / p["chamber_rz_km"]) ** 2
        halo = e < 1.6
        vp[halo] = 4.6
        vs[halo] = 2.5
        layer[halo] = 4
        ch = e < 1.0
        vp[ch] = 3.0
        vs[ch] = 1.1
        layer[ch] = 3
    elif spec.model == "moho":
        vp[:] = 6.0
        vs[:] = 3.46
        layer[:] = 1
        moho = p["moho_km"]
        vp[z >= moho] = 8.1
        vs[z >= moho] = 4.65
        layer[z >= moho] = 2
        grad = (z >= moho) & (z < moho + 3.0)
        vp[grad] = 7.8
    else:  # uniform crust with mild gradient
        vp[:] = 5.8 + 0.012 * z + 0.0 * x
        vs[:] = 3.35 + 0.007 * z + 0.0 * x
        layer[:] = 1
        top = z < 2.0
        vp[top] = 4.0
        vs[top] = 2.2
        layer[top] = 2

    rho = gardner_density(vp)
    sources = []
    for k, s in enumerate(spec.sources):
        s2 = s
        if k == 0 and "depth" in ov:
            s2 = replace(s2, z_km=float(np.clip(ov["depth"], 1.0, spec.depth_km - 3.0)))
        if "dip" in ov and s2.kind == "dc":
            s2 = replace(s2, dip_deg=float(ov["dip"]))
        if "freq" in ov:
            s2 = replace(s2, f0=float(np.clip(ov["freq"], 0.2, 4.0)))
        sources.append(s2)

    cfg = SimConfig(
        vp=vp * 1000.0,
        vs=vs * 1000.0,
        rho=rho,
        dx=spec.dx_m,
        sources=sources,
        stations_km=list(spec.stations_km),
        duration_s=spec.duration_s,
        label=spec.preset_id,
        meta={"layer": layer, "spec": spec},
    )
    return cfg, layer
