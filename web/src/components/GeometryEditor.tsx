import { MouseEvent, useEffect, useRef, useState } from "react";
import { Geometry, LineCfg } from "../api";

type Mode = "line" | "roi" | "calib";

/**
 * Draw the timing line, ROI polygon and ground calibration points on top of a
 * camera frame. All coordinates are normalised (0..1) so the configuration is
 * independent of stream resolution.
 */
export default function GeometryEditor({
  imageUrl,
  value,
  onChange,
}: {
  imageUrl: string | null;
  value: Geometry;
  onChange: (g: Geometry) => void;
}) {
  const [mode, setMode] = useState<Mode>("line");
  const [pending, setPending] = useState<[number, number] | null>(null);
  const [size, setSize] = useState({ w: 16, h: 9 });
  const imgRef = useRef<HTMLImageElement>(null);
  const line = value.line ?? null;
  const roi = value.roi ?? [];
  const calib = value.calibration ?? { image_points: [], world_points: [] };

  useEffect(() => setPending(null), [mode]);

  const pt = (e: MouseEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
    return [Number(x.toFixed(4)), Number(y.toFixed(4))];
  };

  const click = (e: MouseEvent<SVGSVGElement>) => {
    const p = pt(e);
    if (mode === "line") {
      if (!pending) setPending(p);
      else {
        onChange({ ...value, line: { p1: pending, p2: p, direction: line?.direction ?? "any", tolerance: line?.tolerance ?? 0.02 } });
        setPending(null);
      }
    } else if (mode === "roi") {
      onChange({ ...value, roi: [...roi, p] });
    } else {
      const wx = window.prompt("Ground X position of this point in metres (e.g. 0)", "0");
      if (wx === null) return;
      const wy = window.prompt("Ground Y position in metres (e.g. 0)", "0");
      if (wy === null || isNaN(Number(wx)) || isNaN(Number(wy))) return;
      onChange({
        ...value,
        calibration: { image_points: [...calib.image_points, p], world_points: [...calib.world_points, [Number(wx), Number(wy)]] },
      });
    }
  };

  const setDir = (d: LineCfg["direction"]) => line && onChange({ ...value, line: { ...line, direction: d } });
  const W = size.w;
  const H = size.h;
  // arrow perpendicular to the line pointing to the allowed side
  let arrow: JSX.Element | null = null;
  if (line && line.direction !== "any") {
    const mx = ((line.p1[0] + line.p2[0]) / 2) * W;
    const my = ((line.p1[1] + line.p2[1]) / 2) * H;
    const dx = (line.p2[0] - line.p1[0]) * W;
    const dy = (line.p2[1] - line.p1[1]) * H;
    const len = Math.hypot(dx, dy) || 1;
    // "positive" side is where cross(p2-p1, p-p1) > 0, i.e. along normal (-dy, dx)
    const sign = line.direction === "positive" ? 1 : -1;
    const nx = (-dy / len) * sign;
    const ny = (dx / len) * sign;
    const L = Math.min(W, H) * 0.12;
    arrow = (
      <g stroke="#ffd34d" strokeWidth={Math.max(2, W / 300)} fill="#ffd34d">
        <line x1={mx - nx * L} y1={my - ny * L} x2={mx + nx * L} y2={my + ny * L} />
        <circle cx={mx + nx * L} cy={my + ny * L} r={Math.max(4, W / 150)} />
      </g>
    );
  }

  return (
    <div className="geo">
      <div className="row gap-s wrap">
        <div className="seg">
          {(["line", "roi", "calib"] as Mode[]).map((m) => (
            <button key={m} className={mode === m ? "active" : ""} onClick={() => setMode(m)}>
              {m === "line" ? "Timing line" : m === "roi" ? "Region of interest" : "Ground calibration"}
            </button>
          ))}
        </div>
        {mode === "line" && line && (
          <div className="seg">
            {(["any", "positive", "negative"] as const).map((d) => (
              <button key={d} className={line.direction === d ? "active" : ""} onClick={() => setDir(d)}>
                {d === "any" ? "Both directions" : d === "positive" ? "Direction A" : "Direction B"}
              </button>
            ))}
          </div>
        )}
        <button className="btn btn-ghost" onClick={() => onChange(mode === "line" ? { ...value, line: null } : mode === "roi" ? { ...value, roi: null } : { ...value, calibration: null })}>
          Clear {mode === "line" ? "line" : mode === "roi" ? "region" : "calibration"}
        </button>
      </div>
      <p className="muted small">
        {mode === "line" && "Click two points across the course. Runners are timed when their feet cross this line. Use the direction buttons so only runners moving the right way count (the yellow arrow shows the counted direction)."}
        {mode === "roi" && "Click 3+ points to outline where runners can be (excludes spectators, screens, parked vehicles)."}
        {mode === "calib" && "Click at least 4 ground points whose real positions you know (e.g. course corners, line ends) to get positions in metres and runner speeds."}
      </p>
      <div className="geo-stage">
        {imageUrl ? (
          <img ref={imgRef} src={imageUrl} alt="camera frame" onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
        ) : (
          <div className="geo-placeholder">No frame yet - press "Grab frame"</div>
        )}
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" onClick={click}>
          {roi.length > 0 && (
            <polygon points={roi.map((p) => `${p[0] * W},${p[1] * H}`).join(" ")} fill="rgba(80,170,255,.15)" stroke="#4aa8ff" strokeWidth={Math.max(2, W / 400)} />
          )}
          {line && <line x1={line.p1[0] * W} y1={line.p1[1] * H} x2={line.p2[0] * W} y2={line.p2[1] * H} stroke="#ff3b3b" strokeWidth={Math.max(3, W / 250)} />}
          {arrow}
          {pending && <circle cx={pending[0] * W} cy={pending[1] * H} r={Math.max(5, W / 120)} fill="#ff3b3b" />}
          {calib.image_points.map((p, i) => (
            <g key={i}>
              <circle cx={p[0] * W} cy={p[1] * H} r={Math.max(5, W / 140)} fill="#3bd16f" />
              <text x={p[0] * W + 8} y={p[1] * H - 8} fill="#3bd16f" fontSize={Math.max(14, W / 60)}>
                ({calib.world_points[i]?.join(", ")}) m
              </text>
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
}
