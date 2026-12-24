# seismowave

CPU-only 2D elastic seismic-wave simulator: watch the fast **P-wave** (cyan, dilatation `div v`) outrun the destructive **S-wave** (crimson, rotation `curl v`) and the surface Rayleigh waves, solved from first principles with the **Virieux (1986) staggered-grid velocity-stress FDTD** method in pure NumPy.

![seismowave demo](docs/demo.gif)

![six geological presets](docs/proof-sheet.png)

## Physics

The 2D P-SV elastodynamic system is written as coupled first-order velocity-stress equations:

```
rho dvx/dt = d(sxx)/dx + d(sxz)/dz
rho dvz/dt = d(sxz)/dx + d(szz)/dz
d(sxx)/dt  = (lambda + 2 mu) dvx/dx + lambda dvz/dz
d(szz)/dt  = lambda dvx/dx + (lambda + 2 mu) dvz/dz
d(sxz)/dt  = mu (dvx/dz + dvz/dx)
```

with `mu = rho Vs^2`, `lambda = rho (Vp^2 - 2 Vs^2)` and density from Gardner's rule. Velocities and stresses are staggered in space and time (leap-frog, second order). The top boundary `z = 0` is a traction-free surface (`szz = 0`, image-method `sxz`, and the free-surface modulus `4 mu (lambda + mu) / (lambda + 2 mu)`), which supports Rayleigh waves. Sides and bottom are quadratic Cerjan absorbing sponges. The time step obeys the CFL limit `dt <= dx / (Vp_max * sqrt(2))`.

Sources are moment tensors (double-couple with arbitrary dip, or isotropic explosion) driven by a Ricker wavelet; finite faults are chains of sub-sources rupturing at a fraction of the local `Vs`, which produces forward directivity.

Wave types are separated with the Helmholtz decomposition: `P = div v` and `S = curl v`. Three surface stations record `vx(t)` and `vz(t)`; P and S arrival times come from an eikonal (fast-sweeping) first-arrival solve through the velocity model, giving the S-P early-warning lead time, and the peak ground velocity (PGV) is measured from the traces.

## Presets

| Preset | Scenario |
| --- | --- |
| `basin-amplification` | Kanto-style soft sedimentary bowl (low `Vs`) trapping and amplifying S and surface waves (PGV about 3x the bedrock station) |
| `subduction-megathrust` | High-velocity oceanic slab dipping beneath continental crust, dipping double-couple megathrust rupture |
| `strike-slip-rupture` | Shallow crustal fault with a propagating rupture front and forward-directivity pulse |
| `volcanic-magma-chamber` | Low-velocity molten chamber scattering P waves and shadowing S waves |
| `layered-moho` | Crust-mantle Moho: head-wave refraction `Pn` and wide-angle reflection `PmP` |
| `early-warning-race` | High-contrast P vs S race with a three-station seismogram strip and early-warning countdown |

## Install & CLI

```bash
pip install -e ".[dev]"

seismowave list
seismowave measure --preset early-warning-race --json
seismowave render --preset basin-amplification --mode dual --out basin.png
seismowave render --preset layered-moho --depth 4 --freq 1.2 --out moho.png
seismowave sheet --out docs/proof-sheet.png
seismowave demo --out docs/demo.gif
seismowave studio            # http://127.0.0.1:8765
```

`render` and `measure` accept `--depth` (hypocentre km), `--dip` (fault dip deg), `--basin-vs` (km/s) and `--freq` (Hz). Display modes: `dual` (P+S), `velocity`, `stress`.

## Studio

`seismowave studio` serves a dark-mode local web UI with controls for preset, hypocentre depth, fault dip, basin softness (`Vs`), source frequency, snapshot time and display mode, plus a play button and live telemetry (Vp, Vs, S-P lead time, station PGV, basin amplification).

## Development

```bash
ruff check .
pytest
```

## License

MIT
