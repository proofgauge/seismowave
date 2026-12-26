"""Synthetic model and trace checks independent of the large demonstration scenes."""

import gc
import json
import weakref

import numpy as np
import pytest

from seismowave.physics import ElasticSolver, SimConfig, Source, run_simulation
from seismowave.renderer import (
    _sweep,
    eikonal_times,
    measure,
    snapshot_index,
    theoretical_arrivals,
)


def config(duration=0.5):
    shape = (31, 61)
    return SimConfig(
        vp=np.full(shape, 4000.0), vs=np.full(shape, 2000.0), rho=np.full(shape, 2600.0),
        dx=100, sources=[Source(1.0, 1.0, f0=3)], stations_km=[4.0, 1.0],
        duration_s=duration, snapshots=100, sponge_cells=4,
    )


def test_layered_medium_has_no_instantaneous_shortcut():
    # Across ten 100 m cells at 1 km/s and ten at 5 km/s. Every vertical
    # detour is longer, so the analytical minimum for this stencil is 1.2 s.
    speed = np.full((21, 21), 1000.0)
    speed[:, 11:] = 5000
    times = eikonal_times(speed, 100, 0, 1, stride=1)
    assert times[10, 20] == pytest.approx(1.2, abs=1e-12)
    mirrored = eikonal_times(speed[:, ::-1], 100, 2, 1, stride=1)
    np.testing.assert_allclose(mirrored[:, ::-1], times, atol=1e-10)


def test_uniform_solution_and_off_node_source():
    field = eikonal_times(np.full((22, 22), 4000.0), 100, 2.1, 2.1)
    assert field[-1, -1] == pytest.approx(np.sqrt(2) * 100 / 4000)
    assert field.min() > 0


def test_delayed_sources_and_surface_depth():
    speed = np.full((21, 31), 2000.0)
    field = _sweep(speed, 100, [(10, 3, 0.0), (10, 25, 0.1)], 4)
    assert field[0, 3] == pytest.approx(0.5)
    assert field[0, 25] == pytest.approx(0.6)
    res = run_simulation(config())
    p, s = theoretical_arrivals(res, 1.0)
    assert (p, s) == pytest.approx((0.55 / 3 + 0.25, 0.55 / 3 + 0.5))


def test_curl_and_divergence_are_recorded_at_every_step():
    cfg = config()
    res = run_simulation(cfg)
    assert len(res.times) == len(res.t_rec)
    assert res.times[0] == 0 and not res.div[0].any()
    assert snapshot_index(res, res.dt * 0.1) == 0
    solver = ElasticSolver(cfg)
    for n in range(1, res.steps + 1):
        solver.step((n - 1) * res.dt)
        np.testing.assert_allclose(res.rec_div[:, n], solver.divergence()[8, [40, 10]], atol=1e-30)
        np.testing.assert_allclose(res.rec_curl[:, n], solver.curl()[8, [40, 10]], atol=1e-30)


def test_short_record_distinguishes_predictions_and_missing_observations():
    res = run_simulation(config(duration=0.001))
    m = json.loads(json.dumps(measure(res), allow_nan=False))
    assert m["far_station"] == "ST-1"  # receivers are intentionally out of distance order
    assert m["far_station_sp_gap_s"] == m["stations"][0]["sp_gap_s"]
    assert m["pgv_ratio_max_min"] is None
    for station in m["stations"]:
        assert station["trace_onset_s"] is None and station["pgv_rel"] is None
        assert not station["p_in_window"] and not station["s_in_window"]


def test_cached_fields_do_not_retain_simulation():
    res = run_simulation(config())
    theoretical_arrivals(res, 1.0)
    ref = weakref.ref(res)
    del res
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("speed", [np.nan, 0, -2, np.inf])
def test_invalid_velocity(speed):
    with pytest.raises(ValueError):
        eikonal_times(np.full((21, 21), speed), 100, 1, 1)


def test_cli_keeps_silent_trace_distinct_from_model(monkeypatch, capsys):
    from seismowave import cli

    res = run_simulation(config(duration=0.001))
    monkeypatch.setattr(cli, "simulate", lambda *args: res)
    assert cli.main(["measure", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["stations"][0]["trace_onset_s"] is None
    assert cli.main(["measure"]) == 0
    output = capsys.readouterr().out
    assert "outside recording" in output and "PGV=n/a" in output
