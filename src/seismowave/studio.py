"""Zero-dependency dark-mode local interactive web studio for seismowave."""

from __future__ import annotations

import io
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from seismowave.presets import PRESET_ORDER, get_preset, list_presets
from seismowave.renderer import DISPLAY_MODES, measure, render_panel, simulate

_LOCK = threading.Lock()


def build_studio_html() -> str:
    meta = {
        s.preset_id: {
            "title": s.title,
            "depth": s.sources[0].z_km,
            "dip": s.sources[0].dip_deg,
            "freq": s.sources[0].f0,
            "basin_vs": s.params.get("basin_vs", 0.55),
            "duration": s.duration_s,
            "sheet_time": s.sheet_time_s,
        }
        for s in list_presets()
    }
    options = "\n".join(f'<option value="{s.preset_id}">{s.title}</option>' for s in list_presets())
    modes = "\n".join(
        f'<option value="{m}">{lab}</option>'
        for m, lab in zip(DISPLAY_MODES, ("P+S Dual", "Velocity", "Stress"), strict=True)
    )
    return (
        """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>seismowave studio</title>
<style>
:root { color-scheme: dark; }
 :root { --bg:#060912; --panel:#0c1222; --border:#243456; --text:#eef4ff; --muted:#8fa3bf; --p:#3ce6ff; --s:#ff4656; }
 * { box-sizing: border-box; }
 body { margin:0; font-family: ui-monospace, Menlo, monospace; background:var(--bg); color:var(--text); }
 header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; }
 header h1 { margin:0; font-size:16px; letter-spacing:.08em; }
 header span { color:var(--p); font-size:12px; }
 main { display:grid; grid-template-columns:310px 1fr; gap:16px; padding:16px 22px; max-width:1420px; margin:0 auto; }
 .panel { min-width:0; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
 label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:12px; }
 label strong { color:var(--p); }
 select, input[type=range] { width:100%; margin-top:6px; }
 select { background:#091020; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
 input[type=range] { accent-color: var(--s); }
 button { margin-top:14px; width:100%; padding:9px; background:#142240; color:var(--p); border:1px solid var(--p); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; }
 .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; min-height:200px; }
 .metrics { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:12px; }
 .card { background:#080e1d; border:1px solid var(--border); border-radius:6px; padding:10px; }
 .card .k { font-size:10px; color:var(--muted); } .card .v { font-size:14px; font-weight:bold; margin-top:4px; }
 #status { font-size:12px; color:var(--muted); margin-top:10px; }

@media (max-width: 920px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }
  .card { overflow-wrap: anywhere; }
  .preview img { min-height: 0; height: auto; }
}
</style></head><body>
<header><h1>SEISMOWAVE STUDIO</h1><span>Virieux staggered-grid elastic FDTD &middot; P = div v &middot; S = curl v</span></header>
<main>
 <section class="panel">
  <label for="preset">Preset</label><select id="preset">"""
        + options
        + """</select>
  <label for="depth">Hypocentre Depth (km) <strong id="v_depth"></strong></label>
  <input id="depth" type="range" min="1" max="40" step="0.5" />
  <label for="dip">Fault Dip (deg) <strong id="v_dip"></strong></label>
  <input id="dip" type="range" min="0" max="90" step="1" />
  <label for="basin_vs">Basin Softness Vs (km/s) <strong id="v_basin"></strong></label>
  <input id="basin_vs" type="range" min="0.3" max="1.6" step="0.05" />
  <label for="freq">Source Frequency (Hz) <strong id="v_freq"></strong></label>
  <input id="freq" type="range" min="0.3" max="2.5" step="0.05" />
  <label for="time">Snapshot Time (s) <strong id="v_time"></strong></label>
  <input id="time" type="range" min="0" max="26" step="0.25" />
  <label for="mode">Display Mode</label><select id="mode">"""
        + modes
        + """</select>
  <button id="play" type="button" aria-pressed="false">Play / Pause</button>
  <button id="resetBtn" type="button">Reset Preset Defaults</button>
  <div id="status" role="status">Ready</div>
  <button id="retry" type="button" hidden>Retry</button>
 </section>
 <section class="panel preview"><img id="frame" alt="seismowave frame" /><div class="metrics" id="metrics"></div></section>
</main>
<script>
const PRESETS = """
        + json.dumps(meta)
        + """;
const ids = ["depth", "dip", "basin_vs", "freq", "time"];
const framePanel = document.querySelector(".preview");
const play = document.getElementById("play");
const retry = document.getElementById("retry");
const statusLine = document.getElementById("status");
let timer = null, tick = null, playing = false;
let active = null, pending = null;
function applyPresetDefaults() {
  const p = PRESETS[document.getElementById("preset").value];
  document.getElementById("depth").value = p.depth;
  document.getElementById("dip").value = p.dip;
  document.getElementById("basin_vs").value = p.basin_vs;
  document.getElementById("freq").value = p.freq;
  document.getElementById("time").max = p.duration;
  document.getElementById("time").value = p.sheet_time;
  refresh();
}
function queryString() {
  const q = new URLSearchParams();
  q.set("preset", document.getElementById("preset").value);
  q.set("mode", document.getElementById("mode").value);
  for (const id of ids) {
    const v = document.getElementById(id).value;
    q.set(id, v);
    document.getElementById("v_" + (id === "basin_vs" ? "basin" : id)).textContent = Number(v).toFixed(2);
  }
  return q.toString();
}
async function measurements(qs) {
  const resp = await fetch("/api/measure?" + qs);
  if (!resp.ok) throw new Error("Measurement failed");
  const m = await resp.json();
  const far = m.stations.find(s => s.name === m.far_station);
  const cards = [
    ["Vp", m.vp_km_s.toFixed(2) + " km/s"], ["Vs", m.vs_km_s.toFixed(2) + " km/s"],
    ["Model S-P gap " + far.name, far.sp_gap_s.toFixed(2) + " s"], ["Modeled P", far.t_p_s.toFixed(2) + " s"],
  ];
  for (const s of m.stations) cards.push([s.name + " PGV", s.pgv_rel === null ? "n/a" : (s.pgv_rel * 100).toFixed(0) + "%"]);
  if (m.basin_amplification) cards.push(["Basin amplification", "x" + m.basin_amplification.toFixed(2)]);
  return cards.map(c => '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>').join("");
}
function setPlaying(value) {
  playing = value;
  play.setAttribute("aria-pressed", String(playing));
  scheduleNextFrame();
}
function scheduleNextFrame() {
  clearTimeout(tick);
  if (!playing || active !== null || pending !== null) return;
  tick = setTimeout(() => {
    const t = document.getElementById("time");
    const next = Number(t.value) + 0.5;
    t.value = next > Number(t.max) ? 0 : next;
    refresh();
  }, 1500);
}
async function runPending() {
  if (active !== null || pending === null || timer !== null) return;
  active = pending;
  pending = null;
  const frame = document.getElementById("frame");
  const metrics = document.getElementById("metrics");
  try {
    const img = new Image();
    img.id = "frame";
    img.alt = frame.alt;
    img.src = "/api/render?" + active;
    // A failed request can leave the other endpoint busy with the same
    // simulation. Wait for both before starting another pair.
    const [image, report] = await Promise.allSettled([img.decode(), measurements(active)]);
    if (pending !== null) return;
    if (image.status === "rejected" || report.status === "rejected") {
      throw new Error("Incomplete preview");
    }
    frame.replaceWith(img);
    metrics.innerHTML = report.value;
    statusLine.textContent = "Ready";
  } catch {
    if (pending !== null) return;
    setPlaying(false);
    frame.removeAttribute("src");
    metrics.replaceChildren();
    statusLine.textContent = "Preview failed. Retry or adjust the settings.";
    retry.hidden = false;
  } finally {
    active = null;
    if (pending !== null) {
      runPending();
    } else {
      framePanel.setAttribute("aria-busy", "false");
      scheduleNextFrame();
    }
  }
}
function refresh(delay = 0) {
  clearTimeout(timer);
  clearTimeout(tick);
  timer = null;
  const qs = queryString();
  statusLine.textContent = "Simulating elastic wavefield...";
  framePanel.setAttribute("aria-busy", "true");
  retry.hidden = true;
  // Capture edits now, even during the debounce interval. Returning to
  // the parameters already in flight can reuse that exact result.
  pending = qs === active ? null : qs;
  if (pending === null) return;
  if (delay) {
    timer = setTimeout(() => { timer = null; runPending(); }, delay);
  } else {
    runPending();
  }
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
document.getElementById("mode").addEventListener("change", () => refresh());
for (const id of ids) document.getElementById(id).addEventListener("input", () => refresh(200));
retry.addEventListener("click", () => refresh());
play.addEventListener("click", () => {
  if (!retry.hidden) refresh();
  setPlaying(!playing);
});
applyPresetDefaults();
</script></body></html>
"""
    )


def parse_query(qs: dict[str, list[str]]) -> tuple[str, str, float | None, dict[str, float]]:
    preset = qs.get("preset", ["early-warning-race"])[0]
    if preset not in PRESET_ORDER:
        preset = "early-warning-race"
    mode = qs.get("mode", ["dual"])[0]
    if mode not in DISPLAY_MODES:
        mode = "dual"
    t = None
    if qs.get("time") and qs["time"][0] != "":
        try:
            t = float(qs["time"][0])
        except ValueError:
            t = None
    ov: dict[str, float] = {}
    for key in ("depth", "dip", "basin_vs", "freq"):
        if qs.get(key):
            try:
                ov[key] = float(qs[key][0])
            except ValueError:
                continue
    if "depth" in ov:
        spec = get_preset(preset)
        ov["depth"] = min(ov["depth"], spec.depth_km - 3.0)
    return preset, mode, t, ov


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, body: bytes, ctype: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/measure":
                preset, _, _, ov = parse_query(qs)
                with _LOCK:
                    m = measure(simulate(preset, ov))
                self._send(json.dumps(m).encode("utf-8"), "application/json")
                return
            if parsed.path == "/api/render":
                preset, mode, t, ov = parse_query(qs)
                with _LOCK:
                    img = render_panel(preset, t=t, width=960, height=540, mode=mode, overrides=ov)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                self._send(buf.getvalue(), "image/png")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local dark-mode seismowave studio HTTP server."""
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"seismowave studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
