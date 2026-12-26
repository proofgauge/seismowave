"""Command-line interface for seismowave."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seismowave.presets import PRESET_ORDER, list_presets
from seismowave.renderer import (
    DISPLAY_MODES,
    measure,
    render_demo_gif,
    render_panel,
    render_proof_sheet,
    simulate,
)


def _add_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="early-warning-race", choices=PRESET_ORDER, help="Geological preset")
    p.add_argument("--depth", type=float, default=None, help="Hypocentre depth (km)")
    p.add_argument("--dip", type=float, default=None, help="Fault dip (deg)")
    p.add_argument("--basin-vs", type=float, default=None, help="Basin sediment Vs (km/s)")
    p.add_argument("--freq", type=float, default=None, help="Source peak frequency (Hz)")


def _overrides(args: argparse.Namespace) -> dict:
    out = {}
    for key in ("depth", "dip", "basin_vs", "freq"):
        val = getattr(args, key, None)
        if val is not None:
            out[key] = float(val)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seismowave",
        description="2D elastic seismic wave (P & S) propagation and fault-rupture simulator (Virieux FDTD).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all geological presets")

    p_m = sub.add_parser("measure", help="Estimate P/S arrivals and measure synthetic receiver traces")
    p_m.add_argument("--traces", action="store_true", help="Include synthetic receiver samples in JSON")
    _add_overrides(p_m)
    p_m.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON")

    p_r = sub.add_parser("render", help="Render a single frame to PNG")
    _add_overrides(p_r)
    p_r.add_argument("--time", type=float, default=None, help="Snapshot time (s); default preset showcase time")
    p_r.add_argument("--mode", default="dual", choices=DISPLAY_MODES, help="Display mode")
    p_r.add_argument("--out", default="seismowave.png", help="Output PNG path")
    p_r.add_argument("--width", type=int, default=960)
    p_r.add_argument("--height", type=int, default=540)

    p_s = sub.add_parser("sheet", help="Render the 3x2 six-preset proof sheet")
    p_s.add_argument("--out", default="docs/proof-sheet.png")
    p_s.add_argument("--width", type=int, default=1920)
    p_s.add_argument("--height", type=int, default=1140)

    p_d = sub.add_parser("demo", help="Render the animated demo GIF")
    p_d.add_argument("--out", default="docs/demo.gif")
    p_d.add_argument("--width", type=int, default=480)
    p_d.add_argument("--height", type=int, default=270)
    p_d.add_argument("--fps", type=int, default=10)

    p_st = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args) -> int:
    if args.command == "list":
        for spec in list_presets():
            print(f"{spec.preset_id:24s}  {spec.title:34s}  {spec.width_km:5.0f} x {spec.depth_km:4.0f} km  {spec.subtitle}")
        return 0
    if args.command == "measure":
        if args.traces and not args.as_json:
            raise ValueError("--traces requires --json")
        # Measurement needs every station sample but only the final wavefield.
        res = simulate(args.preset, _overrides(args), 1)
        m = measure(res)
        if args.traces:
            m["traces"] = {
                "time_s": res.t_rec.tolist(),
                "vx": res.rec_vx.tolist(),
                "vz": res.rec_vz.tolist(),
                "station_order": [s["name"] for s in m["stations"]],
                "amplitude_basis": "synthetic relative units",
            }
        if args.as_json:
            print(json.dumps(m, indent=2, allow_nan=False))
        else:
            print(f"=== {m['preset']} ===")
            print(f"Vp {m['vp_km_s']:.2f} km/s   Vs {m['vs_km_s']:.2f} km/s   Vp/Vs {m['vp_vs_ratio']:.2f}")
            print(f"dt {m['dt_s'] * 1000:.2f} ms   steps {m['steps']}   duration {m['duration_s']:.1f} s")
            print("Modeled arrivals in seconds (* outside recording), trace onset at 6% of peak")
            for s in m["stations"]:
                p_flag = " " if s["p_in_window"] else "*"
                s_flag = " " if s["s_in_window"] else "*"
                onset = f"{s['trace_onset_s']:.2f}" if s["trace_onset_s"] is not None else "n/a"
                pgv = f"{s['pgv_rel'] * 100:.1f}%" if s["pgv_rel"] is not None else "n/a"
                print(
                    f"  {s['name']:12s} x={s['x_km']:6.1f} km  tP={s['t_p_s']:6.2f}{p_flag}"
                    f"  tS={s['t_s_s']:6.2f}{s_flag}  S-P={s['sp_gap_s']:5.2f}  onset={onset}  PGV={pgv}"
                )
            print(f"Modeled S-P gap at {m['far_station']}: {m['far_station_sp_gap_s']:.2f} s")
            if m.get("basin_amplification") is not None:
                print(f"Basin PGV amplification vs bedrock: x{m['basin_amplification']:.2f}")
        return 0
    if args.command == "render":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = render_panel(
            args.preset, t=args.time, width=args.width, height=args.height, mode=args.mode, overrides=_overrides(args)
        )
        img.save(out)
        print(f"Saved {out} ({img.width}x{img.height})")
        return 0
    if args.command == "sheet":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = render_proof_sheet(args.width, args.height)
        img.save(out)
        print(f"Saved {out} ({img.width}x{img.height})")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.out, width=args.width, height=args.height, fps=args.fps)
        print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
        return 0
    if args.command == "studio":
        from seismowave.studio import serve_studio

        serve_studio(args.host, args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
