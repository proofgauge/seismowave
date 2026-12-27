"""Test suite for seismowave."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from seismowave import __version__
from seismowave.cli import main
from seismowave.physics import ElasticSolver, SimConfig, Source, cfl_limit, ricker, run_simulation
from seismowave.presets import PRESET_ORDER, build_model, get_preset, list_presets
from seismowave.renderer import (
    DISPLAY_MODES,
    measure,
    observed_onset,
    pick_stations,
    render_panel,
    render_proof_sheet,
    simulate,
)
from seismowave.studio import build_studio_html, make_handler, parse_query


def small_config(vp=6000.0, vs=3460.0, courant=0.6, source=None, duration=6.0, nx=241, nz=121, dx=100.0):
    shape = (nz, nx)
    return SimConfig(
        vp=np.full(shape, vp),
        vs=np.full(shape, vs),
        rho=np.full(shape, 2700.0),
        dx=dx,
        sources=[source or Source(x_km=5.0, z_km=5.0, kind="dc", dip_deg=90.0, f0=2.0)],
        stations_km=[19.0],
        duration_s=duration,
        snapshots=6,
        courant=courant,
        sponge_cells=15,
        meta={"layer": np.zeros(shape, dtype=np.int16), "spec": get_preset("early-warning-race")},
    )


def test_version_and_presets():
    assert __version__ == "1.0.0"
    assert len(PRESET_ORDER) == 6
    assert {s.preset_id for s in list_presets()} == set(PRESET_ORDER)
    for s in list_presets():
        assert len(s.stations_km) == 3
    with pytest.raises(KeyError):
        get_preset("nope")


def test_ricker_peak_and_cfl():
    t = np.linspace(0, 4, 4001)
    w = ricker(t, 1.0)
    assert abs(t[np.argmax(w)] - 1.2) < 1e-3
    assert abs(cfl_limit(100.0, 6000.0) - 100.0 / (6000.0 * np.sqrt(2))) < 1e-12


def test_cfl_condition_respected():
    cfg = small_config()
    solver = ElasticSolver(cfg)
    assert solver.dt <= cfl_limit(cfg.dx, float(cfg.vp.max()))


def test_stable_below_cfl_and_unstable_above():
    ok = run_simulation(small_config(courant=0.9, duration=4.0))
    assert np.isfinite(ok.vz_snap).all()
    assert np.abs(ok.vz_snap).max() < 1e-3
    # The above-limit run deliberately overflows the single-precision snapshots.
    with np.errstate(over="ignore"):
        bad = run_simulation(small_config(courant=1.15, duration=4.0))
    peak_ok = np.abs(ok.vz_snap).max()
    peak_bad = np.nanmax(np.abs(bad.vz_snap)) if np.isfinite(bad.vz_snap).any() else np.inf
    assert (not np.isfinite(bad.vz_snap).all()) or peak_bad > 1e3 * peak_ok


def test_free_surface_traction_free():
    solver = ElasticSolver(small_config(duration=1.0))
    for n in range(200):
        solver.step(n * solver.dt)
    assert np.all(solver.szz[0] == 0.0)


def test_p_wave_speed_matches_vp():
    # explosive source in a homogeneous medium: the P front radius grows at Vp
    cfg = small_config(source=Source(x_km=12.0, z_km=6.0, kind="iso", f0=3.0), duration=2.2, nx=241, nz=121)
    res = run_simulation(cfg)
    radii = []
    for k in (1, 4):
        d = np.abs(res.div[k])
        thr = 0.05 * d.max()
        jj, ii = np.nonzero(d > thr)
        r = np.hypot(ii * cfg.dx - 12000.0, jj * cfg.dx - 6000.0)
        radii.append((res.times[k], np.percentile(r, 99.0)))
    speed = (radii[1][1] - radii[0][1]) / (radii[1][0] - radii[0][0])
    assert 5000.0 < speed < 7000.0


def test_p_arrives_before_s_at_distant_station():
    res = simulate("early-warning-race")
    picks = pick_stations(res)
    for p in picks:
        assert p.t_p < p.t_s
    assert picks[-1].sp_gap > picks[0].sp_gap
    onset = observed_onset(res, 2)
    assert abs(onset - picks[2].t_p) < 1.5


def test_basin_pgv_amplification_over_bedrock():
    m = measure(simulate("basin-amplification"))
    assert m["basin_amplification"] > 1.0






def test_zero_nan_inf_all_presets():
    for pid in PRESET_ORDER:
        res = simulate(pid)
        for arr in (res.div, res.curl, res.vx_snap, res.vz_snap, res.stress, res.rec_vx, res.rec_vz):
            assert np.isfinite(arr).all(), pid


def test_measure_fields():
    m = measure(simulate("layered-moho"))
    assert m["vp_km_s"] > m["vs_km_s"]
    assert len(m["stations"]) == 3
    assert m["finite"]
    json.dumps(m)


def test_overrides_change_model():
    spec = get_preset("basin-amplification")
    a, _ = build_model(spec)
    b, _ = build_model(spec, {"basin_vs": 1.2, "depth": 8.0, "freq": 1.5})
    assert b.vs.min() > a.vs.min()
    assert b.sources[0].z_km == 8.0
    assert b.sources[0].f0 == 1.5


def test_renderer_modes_and_sizes():
    for mode in DISPLAY_MODES:
        img = render_panel("early-warning-race", width=480, height=270, mode=mode)
        assert img.size == (480, 270)
        arr = np.asarray(img).astype(int)
        assert arr.std() > 10


def test_proof_sheet(tmp_path):
    img = render_proof_sheet(960, 600)
    assert img.size == (960, 600)


def test_cli_list_measure_render(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for pid in PRESET_ORDER:
        assert pid in out
    assert main(["measure", "--preset", "early-warning-race", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["preset"] == "early-warning-race"
    png = tmp_path / "f.png"
    assert main(["render", "--preset", "volcanic-magma-chamber", "--out", str(png), "--width", "480", "--height", "270"]) == 0
    with Image.open(png) as image:
        assert image.size == (480, 270)


def test_studio_html_and_query():
    html = build_studio_html()
    for token in ("preset", "depth", "dip", "basin_vs", "freq", "mode", "P+S Dual"):
        assert token in html
    preset, mode, t, ov = parse_query({"preset": ["layered-moho"], "mode": ["stress"], "time": ["3"], "dip": ["30"]})
    assert (preset, mode, t, ov) == ("layered-moho", "stress", 3.0, {"dip": 30.0})
    assert parse_query({"preset": ["bad"], "mode": ["bad"]})[:2] == ("early-warning-race", "dual")


def test_studio_http_endpoints():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert b"SEISMOWAVE STUDIO" in urllib.request.urlopen(base + "/").read()
        m = json.loads(urllib.request.urlopen(base + "/api/measure?preset=early-warning-race").read())
        assert m["preset"] == "early-warning-race"
        png = urllib.request.urlopen(base + "/api/render?preset=early-warning-race&mode=velocity&time=8").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()

