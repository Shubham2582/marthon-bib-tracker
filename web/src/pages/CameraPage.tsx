import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Camera, del, EventT, Geometry, get, patch, PassageT, post, withKey } from "../api";
import GeometryEditor from "../components/GeometryEditor";
import { Badge, Card, confirmAction, Empty, Field, Loading, StatusBadge, Tabs, useAction } from "../components/ui";
import { fmtClock, useInterval, useLive, useLoad } from "../util";

type LiveTrack = { id: number; bib: string | null; confirmed: boolean; confidence: number; x: number; y: number; world: [number, number] | null };

export default function CameraPage() {
  const id = Number(useParams().id);
  const cam = useLoad(() => get<Camera>(`/api/cameras/${id}`), [id]);
  const ev = useLoad(() => (cam.data ? get<EventT>(`/api/events/${cam.data.event_id}`) : Promise.resolve(null)), [cam.data?.event_id]);
  const [tab, setTab] = useState<"live" | "setup">("live");
  const running = !!cam.data?.runtime && ["live", "connecting", "reconnecting", "starting"].includes(cam.data.runtime.state);
  useInterval(() => cam.reload(), running ? 2000 : 6000);
  useEffect(() => {
    if (cam.data && !cam.data.geometry?.line && !running) setTab("setup");
    // only on first load
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cam.data?.id]);

  if (!cam.data) return <div className="page"><Loading error={cam.error} loading={cam.loading} /></div>;
  const c = cam.data;
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link className="muted small" to={`/events/${c.event_id}?tab=cameras`}>← {ev.data?.name ?? "Event"}</Link>
          <h1>
            {c.name} <StatusBadge status={c.runtime?.state ?? "stopped"} />
          </h1>
          <span className="muted small ellipsis">{c.source_uri}</span>
        </div>
        <Controls cam={c} reload={cam.reload} running={running} />
      </header>
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "live", label: "Live view" }, { id: "setup", label: "Camera setup" }]} />
      {tab === "live" ? <Live cam={c} ev={ev.data} running={running} /> : <Setup cam={c} ev={ev.data} reload={cam.reload} />}
    </div>
  );
}

function Controls({ cam, reload, running }: { cam: Camera; reload: () => void; running: boolean }) {
  const { busy, run } = useAction();
  return (
    <div className="row gap-s">
      {running ? (
        <button className="btn btn-danger" disabled={busy} onClick={async () => { await run(() => post(`/api/cameras/${cam.id}/stop`), "Stopped"); reload(); }}>
          Stop
        </button>
      ) : (
        <button className="btn btn-primary" disabled={busy || !cam.enabled} onClick={async () => { await run(() => post(`/api/cameras/${cam.id}/start`), "Starting"); reload(); }}>
          Start
        </button>
      )}
      {running && (
        <button className="btn" disabled={busy} onClick={async () => { await run(() => post(`/api/cameras/${cam.id}/restart`), "Restarted"); reload(); }}>
          Restart
        </button>
      )}
    </div>
  );
}

function Live({ cam, ev, running }: { cam: Camera; ev: EventT | null; running: boolean }) {
  const [passages, setPassages] = useState<PassageT[]>(cam.recent_passages ?? []);
  const [tracks, setTracks] = useState<LiveTrack[]>([]);
  const [nonce, setNonce] = useState(0);
  useEffect(() => setPassages(cam.recent_passages ?? []), [cam.recent_passages]);
  useEffect(() => setNonce((n) => n + 1), [running]);
  const connected = useLive(
    [`camera.${cam.id}.tracks`, `event.${cam.event_id}.passage`],
    (m) => {
      if (m.topic.endsWith(".tracks")) setTracks((m.data as { tracks: LiveTrack[] }).tracks);
      else if ((m.data as { camera_id?: number }).camera_id === cam.id) setPassages((p) => [m.data as unknown as PassageT, ...p].slice(0, 50));
    },
    running,
  );
  const rt = cam.runtime;
  return (
    <div className="grid grid-side">
      <Card title="Live feed" actions={<Badge tone={connected ? "ok" : "neutral"}>{connected ? "connected" : "idle"}</Badge>}>
        {running ? (
          <img className="live" key={nonce} src={withKey(`/api/cameras/${cam.id}/preview.mjpg`)} alt="live preview" />
        ) : (
          <Empty>Camera is not running. {rt?.state === "error" && <span className="text-err">Last error: {rt.error}</span>}</Empty>
        )}
        {rt && (
          <div className="stats">
            <div><b>{rt.processing_fps}</b><span>proc fps</span></div>
            <div><b>{rt.source?.read_fps ?? 0}</b><span>source fps</span></div>
            <div><b>{rt.avg_latency_ms ?? "-"}</b><span>ms / frame</span></div>
            <div><b>{rt.active_tracks}</b><span>tracked now</span></div>
            <div><b>{rt.passages}</b><span>passages</span></div>
            <div><b>{rt.source?.reconnects ?? 0}</b><span>reconnects</span></div>
            <div><b>{rt.source ? `${rt.source.width}×${rt.source.height}` : "-"}</b><span>resolution</span></div>
          </div>
        )}
        {tracks.length > 0 && (
          <table className="table small">
            <thead><tr><th>Track</th><th>Bib</th><th>Confidence</th><th>Position</th></tr></thead>
            <tbody>
              {tracks.map((t) => (
                <tr key={t.id}>
                  <td>#{t.id}</td>
                  <td className="bib">{t.bib ?? "…"}{t.bib && !t.confirmed && "?"}</td>
                  <td>{(t.confidence * 100).toFixed(0)}%</td>
                  <td className="mono muted">{t.world ? `${t.world[0].toFixed(1)} m, ${t.world[1].toFixed(1)} m` : `${(t.x * 100).toFixed(0)}%, ${(t.y * 100).toFixed(0)}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      <Card title="Passages at this camera">
        {passages.length === 0 && <Empty>None yet.</Empty>}
        <ul className="plain feed">
          {passages.map((p) => (
            <li key={p.id} className="row between">
              <span className="bib">{p.bib ?? "unidentified"}</span>
              <span className="mono">{fmtClock(p.time, ev?.timezone)}</span>
              {p.status === "duplicate" ? <Badge>dup</Badge> : p.confirmed ? <Badge tone="ok">ok</Badge> : <Badge tone="warn">check</Badge>}
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

function Setup({ cam, ev, reload }: { cam: Camera; ev: EventT | null; reload: () => void }) {
  const [geo, setGeo] = useState<Geometry>(cam.geometry || {});
  const [frame, setFrame] = useState<string | null>(null);
  const [name, setName] = useState(cam.name);
  const [uri, setUri] = useState(cam.source_uri);
  const [cp, setCp] = useState(String(cam.checkpoint_id ?? ""));
  const [fps, setFps] = useState(cam.max_fps);
  const [offset, setOffset] = useState(cam.clock_offset);
  const [auto, setAuto] = useState(cam.autostart);
  const [enabled, setEnabled] = useState(cam.enabled);
  const { busy, run } = useAction();
  const grab = async () => {
    await run(async () => {
      const res = await fetch(withKey(`/api/cameras/${cam.id}/snapshot.jpg?t=${Date.now()}`));
      if (!res.ok) throw new Error((await res.json().catch(() => ({ detail: res.statusText }))).detail);
      const blob = await res.blob();
      setFrame((old) => {
        if (old) URL.revokeObjectURL(old);
        return URL.createObjectURL(blob);
      });
    });
  };
  useEffect(() => {
    grab();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cam.id]);
  const save = async () => {
    const g: Geometry = { ...geo };
    if (g.roi && g.roi.length < 3) g.roi = null;
    if (g.calibration && g.calibration.image_points.length < 4) {
      if (!confirmAction("Calibration needs at least 4 points; save without calibration?")) return;
      g.calibration = null;
    }
    await run(
      () =>
        patch(`/api/cameras/${cam.id}`, {
          name, source_uri: uri, checkpoint_id: cp ? Number(cp) : null, max_fps: fps, clock_offset: offset,
          autostart: auto, enabled, geometry: g,
        }),
      cam.runtime ? "Saved - restart the camera to apply" : "Saved",
    );
    reload();
  };
  return (
    <div className="grid grid-side">
      <Card title="Timing geometry" actions={<button className="btn" disabled={busy} onClick={grab}>Grab frame</button>}>
        <GeometryEditor imageUrl={frame} value={geo} onChange={setGeo} />
      </Card>
      <div className="stack">
        <Card title="Camera">
          <div className="stack">
            <Field label="Name"><input value={name} onChange={(e) => setName(e.target.value)} /></Field>
            <Field label="Source URI" hint="RTSP/RTMP/SRT/HLS URL, webcam index, or a server video file"><input value={uri} onChange={(e) => setUri(e.target.value)} /></Field>
            <Field label="Checkpoint">
              <select value={cp} onChange={(e) => setCp(e.target.value)}>
                <option value="">(none)</option>
                {ev?.checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </Field>
            <Field label={`Max processing rate: ${fps} fps`} hint="Higher = better timing resolution, more CPU/GPU. 8-15 fps is typical.">
              <input type="range" min={1} max={30} step={1} value={fps} onChange={(e) => setFps(Number(e.target.value))} />
            </Field>
            <Field label="Clock offset (s)" hint="Added to capture time, to align this camera's clock with official race time.">
              <input type="number" step={0.01} value={offset} onChange={(e) => setOffset(Number(e.target.value))} />
            </Field>
            <label className="row gap-s"><input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} /> Enabled</label>
            <label className="row gap-s"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Start automatically with the server</label>
            <button className="btn btn-primary" disabled={busy} onClick={save}>Save configuration</button>
          </div>
        </Card>
        <Card title="Checklist">
          <ul className="plain small">
            <li>{geo.line ? "✓" : "✗"} Timing line across the full course width</li>
            <li>{geo.line?.direction && geo.line.direction !== "any" ? "✓" : "–"} Direction set (ignores runners going back)</li>
            <li>{geo.roi && geo.roi.length >= 3 ? "✓" : "–"} Region of interest (optional)</li>
            <li>{geo.calibration && geo.calibration.image_points.length >= 4 ? "✓" : "–"} Ground calibration for metres &amp; speed (optional)</li>
            <li>Bibs should be ≥ 25 px tall in the frame: zoom the camera in rather than out.</li>
            <li>Mount the camera facing runners, slightly elevated, so bibs aren't hidden in packs.</li>
          </ul>
        </Card>
        <Card title="Remove">
          <button className="btn btn-danger" onClick={async () => { if (confirmAction("Delete this camera?")) { await run(() => del(`/api/cameras/${cam.id}`)); location.href = `/events/${cam.event_id}?tab=cameras`; } }}>
            Delete camera
          </button>
        </Card>
      </div>
    </div>
  );
}
