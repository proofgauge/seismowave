"""Compare one band and a partial final band with full-grid differences."""

import numpy as np
import pytest

from seismowave.physics import ElasticSolver, SimConfig


def _reference_step(solver, fields):
    """Evaluate the source-free equations with fresh differences each time."""
    vx, vz, sxx, szz, sxz = fields
    c = solver.dt / solver.cfg.dx
    dz = np.empty_like(vx)
    dz[0] = 2.0 * sxz[0]
    dz[1:] = np.diff(sxz, axis=0)
    vx[:, :-1] += c * solver.bx[:, :-1] * (np.diff(sxx, axis=1) + dz[:, :-1])
    vz[:-1, 1:] += c * solver.bz[:-1, 1:] * (
        np.diff(sxz[:-1], axis=1) + np.diff(szz[:, 1:], axis=0)
    )
    dx = np.diff(vx, axis=1, prepend=vx[:, :1])
    dz = np.diff(vz, axis=0)
    sxx[1:] += c * (solver.lam2mu[1:] * dx[1:] + solver.lam[1:] * dz)
    szz[1:] += c * (solver.lam[1:] * dx[1:] + solver.lam2mu[1:] * dz)
    surf = 4.0 * solver.mu[0] * (solver.lam[0] + solver.mu[0]) / solver.lam2mu[0]
    sxx[0] += c * surf * dx[0]
    szz[0] = 0.0
    sxz[:-1, :-1] += c * solver.mu_xz[:-1, :-1] * (
        np.diff(vx[:, :-1], axis=0) + np.diff(vz[:-1], axis=1)
    )
    for arr in fields:
        arr *= solver.sponge


@pytest.mark.parametrize("shape", [(13, 19), (137, 185)])
def test_reused_stencils_match_fresh_differences_at_every_boundary(shape):
    rng = np.random.default_rng(5)
    grid = rng.random(shape)
    solver = ElasticSolver(SimConfig(
        vp=5200 + 250 * grid, vs=3100 + 100 * grid, rho=2600 + 50 * grid,
        dx=100.0, duration_s=0.15, sources=[], stations_km=[], sponge_cells=3,
    ))
    actual = solver.vx, solver.vz, solver.sxx, solver.szz, solver.sxz
    for field in actual:
        field[:] = rng.standard_normal(grid.shape)
    expected = [field.copy() for field in actual]
    for n in range(4):
        _reference_step(solver, expected)
        solver.step(n * solver.dt)
        for index, got in enumerate(actual):
            assert got.tobytes() == expected[index].tobytes()
