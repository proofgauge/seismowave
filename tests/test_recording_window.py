"""Cross-check material arithmetic and record boundaries using synthetic arrays."""

import json
from dataclasses import replace

import numpy as np
import pytest

from seismowave import cli
from seismowave.physics import ElasticSolver, SimConfig, Source, cfl_limit, run_simulation
from seismowave.renderer import measure


def medium(dtype=float):
    def field(v):
        return np.full((31, 61), v, dtype=dtype)

    return SimConfig(
        field(6000), field(3400), field(2700), 100,
        [Source(1, 1, f0=5)], [1.5, 2.0], 0.251, snapshots=60, sponge_cells=3,
    )


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float32])
def test_integer_materials_match_double_precision(dtype):
    cfg = medium(dtype)
    solver = ElasticSolver(cfg)
    assert solver.mu[5, 5] == 2700 * 3400**2
    assert solver.lam2mu[5, 5] == 2700 * 6000**2
    a, b = run_simulation(cfg), run_simulation(medium())
    assert np.any(a.rec_vx)
    np.testing.assert_array_equal(a.rec_vx, b.rec_vx)
    np.testing.assert_array_equal(a.stress, b.stress)


@pytest.mark.parametrize("duration", [1e-4, 0.25, 0.251])
def test_record_ends_exactly_at_requested_time(duration):
    cfg = replace(medium(), duration_s=duration)
    full = run_simulation(cfg)
    assert full.t_rec[-1] == full.times[-1] == duration
    assert full.dt <= cfg.courant * cfl_limit(cfg.dx, 6000)
    np.testing.assert_allclose(np.diff(full.t_rec), full.dt, atol=1e-15)
    np.testing.assert_array_equal(full.t_rec, full.times)
    final = run_simulation(replace(cfg, snapshots=1))
    assert final.times.tolist() == [duration]
    assert measure(final) == measure(full)
    np.testing.assert_array_equal(full.div[-1], final.div[0])


@pytest.mark.parametrize("params", [
    {"dx": 0}, {"duration_s": np.nan}, {"rho": np.ones((1, 1))},
    {"stations_km": [-1.0]}, {"sources": [Source(1, 1, f0=0)]},
])
def test_invalid_inputs(params):
    with pytest.raises(ValueError):
        run_simulation(replace(medium(), **params))


def test_measure_export_reproduces_recorded_onsets(monkeypatch, capsys):
    def small_run(key, overrides, count):
        assert count == 1
        return run_simulation(replace(medium(), snapshots=count))

    monkeypatch.setattr(cli, "simulate", small_run)
    cli.main(["measure", "--json", "--traces"])
    report = json.loads(capsys.readouterr().out)
    traces = report["traces"]
    assert traces["time_s"][-1] == report["duration_s"]
    for i, station in enumerate(report["stations"]):
        assert station["name"] == traces["station_order"][i]
        speed = np.hypot(traces["vx"][i], traces["vz"][i])
        index = np.flatnonzero(speed >= 0.06 * speed.max())[0]
        assert station["trace_onset_s"] == traces["time_s"][index]
