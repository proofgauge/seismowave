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

The display separates compressional and shear motion with `P = div v` and `S = curl v`.
Three receivers record velocity histories. Station amplitudes are relative to the largest peak
in the synthetic recording. They have no calibration to physical ground motion.

## Read the station measurements

This is an educational simulation. It has no live seismic data, event detection, communication
latency or alert model. **The S−P interval does not predict usable warning time.**

- `t_p_s` and `t_s_s` are modeled surface arrivals. Fast sweeping solves the first-order
  eikonal equation on the wavefield grid, with every rupture point, its source delay
  and an illustrative pulse-onset offset of `0.55 / f0` seconds. P and S are solved separately.
  The grid approximation can shift times near interfaces.
- `trace_onset_s` is the first recorded sample reaching 6% of the receiver's peak
  vector speed. It is an amplitude threshold, independent of the travel-time solution.
  `p_in_window` and `s_in_window` indicate which modeled times fall within the recording.
- `pgv_rel` uses the entire record. A silent record has no measurable relative peak or
  onset and uses JSON `null`. A small threshold crossing can be sensitive to numerical noise.
- `far_station` identifies the largest horizontal offset from the primary source.
  `far_station_sp_gap_s` replaces the old name `far_station_sp_lead_s`, which is retained
  as an alias for existing JSON readers.

### Reproduce a receiver measurement

```bash
seismowave measure --preset layered-moho --json --traces > receivers.json
```

The optional `traces` object contains a common `time_s` vector, a
`station_order` list and two component arrays, `vx` and `vz`. Each row is
one receiver in relative synthetic units. For a non-silent trace, take
`hypot(vx, vz)` and locate the first sample reaching 6% of that row's peak
to reproduce `trace_onset_s`.

The solver chooses a uniform time step no larger than the requested Courant
step so the final timestamp equals the requested duration. Measurement keeps
only the last full wavefield and all receiver samples. Snapshot count affects
image storage independently of receiver sampling. Integer-valued speed and
density arrays are promoted before computing the elastic moduli.

### Check a layered example

```python
import numpy as np
from seismowave.renderer import eikonal_times

speed = np.full((21, 21), 1000.0)  # m/s
speed[:, 11:] = 5000.0
times = eikonal_times(speed, 100, 0, 1, stride=1)
print(times[10, 20])  # 1.2 s
```

The direct path crosses ten 100 m steps at 1000 m/s and ten at 5000 m/s.
Using only the speed at the destination would incorrectly give 0.4 s.

## Presets

| Preset | Scenario |
| --- | --- |
| `basin-amplification` | Kanto-style soft sedimentary bowl (low `Vs`) trapping and amplifying S and surface waves (PGV about 3x the bedrock station) |
| `subduction-megathrust` | High-velocity oceanic slab dipping beneath continental crust, dipping double-couple megathrust rupture |
| `strike-slip-rupture` | Shallow crustal fault with a propagating rupture front and forward-directivity pulse |
| `volcanic-magma-chamber` | Low-velocity molten chamber scattering P waves and shadowing S waves |
| `layered-moho` | Crust-mantle Moho: head-wave refraction `Pn` and wide-angle reflection `PmP` |
| `early-warning-race` | Modeled P and S travel times alongside three simulated receiver traces |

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

`seismowave studio` serves a dark-mode local web UI with controls for preset, hypocentre depth, fault dip, basin softness (`Vs`), source frequency, snapshot time and display mode, plus a play button and live telemetry (Vp, Vs, modeled S-P gap, station PGV, basin amplification).

The first view runs the whole model. Changing the time or display mode can
reuse the same cached wavefield. A change to the material or source can
require another simulation. One tab sends at most one pair of image and
measurement requests at a time. If you edit controls during a calculation,
Studio finishes that pair and requests only the latest settings. It shows
the image and measurements together. Playback waits for a complete pair
before advancing. On failure the preview clears and **Retry** repeats
the current settings.

The solver reuses four small arrays for differences and products. Each
holds at most 24,576 float64 values or one full row for wider grids.
This bound applies only to temporary work arrays. Field, snapshot and
cache storage still depend on the model. All velocity updates finish
before stress updates begin. Grid spacing, time steps and precision
remain unchanged.

## Development

```bash
ruff check .
pytest
```

## License

MIT

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `seismowave studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
It waits up to four minutes for the first simulated image, delays responses
during playback, and checks recovery from a failed measurement.
Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with
that Playwright browser installed.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## Replacing a PNG

Use `.png` for a still frame or proof sheet and `.gif` for the animated
demo. The CLI checks the extension before rendering.

```sh
seismowave render --out figures/frame.png
seismowave sheet --out figures/sheet.png
```

Choose a writable folder with room for a second copy. The exporter checks
the destination before rendering, writes a temporary PNG alongside it and
verifies the format, dimensions and PNG structure before replacement. A
failed or interrupted encode leaves the previous file intact. Choose a
regular file without symbolic or hard links. Avoid concurrent writers.
The final file check cannot prevent every race or protect against power loss.

Run `python -m pytest -q tests/test_png_output.py` to check interrupted
writes, links, output names and the pixels in a successful replacement.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
