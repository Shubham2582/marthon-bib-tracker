import { FormEvent, useCallback, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  Camera,
  del,
  EventT,
  get,
  Participant,
  PassageT,
  patch,
  post,
  Results,
  TrackRec,
  upload,
  withKey,
} from "../api";
import { Badge, Card, confirmAction, Empty, Field, Loading, Modal, StatusBadge, Tabs, useAction, useToast } from "../components/ui";
import { download, fmtClock, fmtDate, fmtDuration, fromLocalInput, toLocalInput, useInterval, useLive, useLoad } from "../util";

type Tab = "overview" | "startlist" | "cameras" | "results" | "review" | "runner";

export default function EventDetail() {
  const id = Number(useParams().id);
  const [params, setParams] = useSearchParams();
  const tab = (params.get("tab") as Tab) || "results";
  const ev = useLoad(() => get<EventT>(`/api/events/${id}`), [id]);
  const setTab = (t: Tab) => setParams({ tab: t });

  if (!ev.data) return <div className="page"><Loading error={ev.error} loading={ev.loading} /></div>;
  const e = ev.data;
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link to="/events" className="muted small">← Events</Link>
          <h1>{e.name}</h1>
          <span className="muted">
            {e.date} · {e.participants} runners · {e.gun_time ? `gun ${fmtDate(e.gun_time)}` : "gun time not set"}
          </span>
        </div>
      </header>
      <Tabs<Tab>
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "results", label: "Live results" },
          { id: "review", label: "Review" },
          { id: "cameras", label: "Cameras" },
          { id: "startlist", label: "Start list" },
          { id: "runner", label: "Runner lookup" },
          { id: "overview", label: "Settings" },
        ]}
      />
      {tab === "overview" && <Overview ev={e} reload={ev.reload} />}
      {tab === "startlist" && <StartList ev={e} reload={ev.reload} />}
      {tab === "cameras" && <Cameras ev={e} />}
      {tab === "results" && <LiveResults ev={e} />}
      {tab === "review" && <Review ev={e} />}
      {tab === "runner" && <RunnerLookup ev={e} />}
    </div>
  );
}

// ------------------------------------------------------------------ settings
function Overview({ ev, reload }: { ev: EventT; reload: () => void }) {
  const { busy, run } = useAction();
  const [gun, setGun] = useState(toLocalInput(ev.gun_time));
  const [cpName, setCpName] = useState("");
  const [cpDist, setCpDist] = useState("");
  const [pipeline, setPipeline] = useState(JSON.stringify(ev.pipeline || {}, null, 2));
  const fire = async () => {
    if (!confirmAction("Set the gun time to NOW (server clock)?")) return;
    await run(() => post(`/api/events/${ev.id}/start-gun`), "Gun time set");
    reload();
  };
  const saveGun = async () => {
    await run(() => patch(`/api/events/${ev.id}`, { gun_time: fromLocalInput(gun) }), "Saved");
    reload();
  };
  const addCp = async (e: FormEvent) => {
    e.preventDefault();
    const order = Math.max(0, ...ev.checkpoints.filter((c) => !c.is_finish).map((c) => c.order)) + 1;
    await run(() => post(`/api/events/${ev.id}/checkpoints`, { name: cpName, order, distance_m: cpDist ? Number(cpDist) : null }), "Checkpoint added");
    setCpName("");
    setCpDist("");
    reload();
  };
  const savePipeline = async () => {
    let obj: unknown;
    try {
      obj = JSON.parse(pipeline || "{}");
    } catch {
      alert("Invalid JSON");
      return;
    }
    await run(() => patch(`/api/events/${ev.id}`, { pipeline: obj }), "Recognition settings saved");
    reload();
  };
  return (
    <div className="grid grid-2">
      <Card title="Race clock">
        <Field label="Gun time (local)">
          <input type="datetime-local" step="0.01" value={gun} onChange={(e) => setGun(e.target.value)} />
        </Field>
        <div className="row gap-s">
          <button className="btn" disabled={busy} onClick={saveGun}>Save</button>
          <button className="btn btn-danger" disabled={busy} onClick={fire}>Fire gun now</button>
        </div>
        <p className="muted small">Elapsed times = passage time − gun time (or the runner's wave start from the start list).</p>
      </Card>
      <Card title="Checkpoints">
        <table className="table">
          <tbody>
            {ev.checkpoints.map((c) => (
              <tr key={c.id}>
                <td>{c.name} {c.is_finish && <Badge tone="info">finish</Badge>}</td>
                <td className="muted">{c.distance_m ? `${(c.distance_m / 1000).toFixed(2)} km` : ""}</td>
                <td className="right">
                  {!c.is_finish && (
                    <button className="btn btn-ghost" onClick={async () => { if (confirmAction(`Delete ${c.name}?`)) { await run(() => del(`/api/checkpoints/${c.id}`)); reload(); } }}>
                      Delete
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <form className="row gap-s" onSubmit={addCp}>
          <input required placeholder="e.g. 10K split" value={cpName} onChange={(e) => setCpName(e.target.value)} />
          <input type="number" min={0} placeholder="distance (m)" value={cpDist} onChange={(e) => setCpDist(e.target.value)} />
          <button className="btn" disabled={busy}>Add</button>
        </form>
      </Card>
      <Card title="Recognition settings (advanced)">
        <p className="muted small">
          Overrides applied to every camera and job of this event. Example: {"{"}"bib": {"{"}"pattern": "^\\d{"{"}3,5{"}"}$", "start_list_only": true{"}"}{"}"} restricts reads to 3–5 digit registered bibs.
        </p>
        <textarea rows={8} className="mono" value={pipeline} onChange={(e) => setPipeline(e.target.value)} />
        <button className="btn" disabled={busy} onClick={savePipeline}>Save settings</button>
      </Card>
      <Card title="Danger zone">
        <button
          className="btn btn-danger"
          onClick={async () => {
            if (confirmAction(`Delete event "${ev.name}" with all its passages, cameras and runners?`)) {
              await run(() => del(`/api/events/${ev.id}`));
              location.href = "/events";
            }
          }}
        >
          Delete event
        </button>
      </Card>
    </div>
  );
}

// ------------------------------------------------------------------ start list
function StartList({ ev, reload }: { ev: EventT; reload: () => void }) {
  const [q, setQ] = useState("");
  const list = useLoad(() => get<{ total: number; items: Participant[] }>(`/api/events/${ev.id}/participants?limit=200&q=${encodeURIComponent(q)}`), [ev.id, q]);
  const { busy, run } = useAction();
  const toast = useToast();
  const [replace, setReplace] = useState(false);
  const onFile = async (f: File | undefined) => {
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const r = await run(() => upload<{ added: number; skipped_duplicates: number; error_count: number; errors: string[] }>(`/api/events/${ev.id}/participants/import?replace=${replace}`, fd));
    if (r) {
      toast(r.error_count ? "err" : "ok", `Imported ${r.added} runners, ${r.skipped_duplicates} duplicates skipped${r.error_count ? `, ${r.error_count} rows rejected: ${r.errors.slice(0, 3).join("; ")}` : ""}`);
      list.reload();
      reload();
    }
  };
  const [bib, setBib] = useState("");
  const [name, setName] = useState("");
  const add = async (e: FormEvent) => {
    e.preventDefault();
    if (await run(() => post(`/api/events/${ev.id}/participants`, { bib, name: name || null }), "Runner added")) {
      setBib("");
      setName("");
      list.reload();
      reload();
    }
  };
  return (
    <div className="grid grid-side">
      <Card title={`Runners (${list.data?.total ?? 0})`} actions={<input placeholder="Search bib, name, club" value={q} onChange={(e) => setQ(e.target.value)} />}>
        <Loading error={list.error} />
        {list.data?.items.length === 0 && <Empty>No runners. Import a CSV start list - it makes recognition much more reliable.</Empty>}
        <table className="table">
          <thead>
            <tr><th>Bib</th><th>Name</th><th>Gender</th><th>Category</th><th>Club</th><th>Wave</th></tr>
          </thead>
          <tbody>
            {list.data?.items.map((p) => (
              <tr key={p.id}>
                <td className="bib">{p.bib}</td>
                <td>{p.name}</td>
                <td>{p.gender}</td>
                <td>{p.category}</td>
                <td>{p.club}</td>
                <td className="muted">{p.wave_start ? fmtClock(p.wave_start) : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <div className="stack">
        <Card title="Import CSV">
          <p className="muted small">
            Needs a <b>bib</b> column; optional name (or first/last name), gender, category, club, wave_start (clock time, ISO time or offset like 0:05:00 from the gun). Comma, semicolon or tab separated.
          </p>
          <label className="row gap-s small">
            <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace existing list
          </label>
          <input type="file" accept=".csv,.txt,.tsv" disabled={busy} onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
          <p className="muted small">With a start list, near-miss reads snap to a registered bib (e.g. 1Z34 → 1234), and ambiguous letter/digit bibs (B907 vs 8907) are resolved.</p>
        </Card>
        <Card title="Add runner">
          <form className="stack" onSubmit={add}>
            <input required placeholder="Bib" value={bib} onChange={(e) => setBib(e.target.value)} />
            <input placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
            <button className="btn" disabled={busy}>Add</button>
          </form>
        </Card>
        <Card title="Clear">
          <button className="btn btn-danger" onClick={async () => { if (confirmAction("Remove all runners from this event?")) { await run(() => del(`/api/events/${ev.id}/participants`), "Start list cleared"); list.reload(); reload(); } }}>
            Remove all runners
          </button>
        </Card>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ cameras
function Cameras({ ev }: { ev: EventT }) {
  const cams = useLoad(() => get<Camera[]>(`/api/cameras?event_id=${ev.id}`), [ev.id]);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("Finish camera");
  const [uri, setUri] = useState("");
  const [cp, setCp] = useState<string>(String(ev.checkpoints.find((c) => c.is_finish)?.id ?? ""));
  const { busy, run } = useAction();
  useInterval(() => cams.reload(), 3000);
  const create = async (e: FormEvent) => {
    e.preventDefault();
    const c = await run(() => post<Camera>("/api/cameras", { event_id: ev.id, name, source_uri: uri, checkpoint_id: cp ? Number(cp) : null }), "Camera added");
    if (c) location.href = `/cameras/${c.id}`;
  };
  return (
    <>
      <div className="row between">
        <p className="muted">Each camera watches one checkpoint. Draw the timing line on the camera page, then start it.</p>
        <button className="btn btn-primary" onClick={() => setOpen(true)}>Add camera</button>
      </div>
      <Loading error={cams.error} />
      {cams.data?.length === 0 && <Empty>No cameras yet.</Empty>}
      <div className="grid grid-3">
        {cams.data?.map((c) => (
          <Link to={`/cameras/${c.id}`} key={c.id} className="card card-link">
            <div className="row between">
              <h3>{c.name}</h3>
              <StatusBadge status={c.runtime?.state ?? "stopped"} />
            </div>
            <p className="muted small ellipsis">{c.source_uri}</p>
            <p className="small">
              {ev.checkpoints.find((x) => x.id === c.checkpoint_id)?.name ?? "no checkpoint"} · {c.geometry?.line ? "line set" : <span className="text-warn">no timing line</span>}
            </p>
            {c.runtime && <p className="muted small">{c.runtime.processing_fps} fps · {c.runtime.passages} passages · {c.runtime.active_tracks} tracked</p>}
          </Link>
        ))}
      </div>
      <Modal open={open} title="Add camera" onClose={() => setOpen(false)}>
        <form className="stack" onSubmit={create}>
          <Field label="Name"><input required value={name} onChange={(e) => setName(e.target.value)} /></Field>
          <Field label="Source" hint="rtsp://user:pass@ip:554/stream · rtmp:// · srt:// · https://…/live.m3u8 · webcam index (0) · a video file path on the server (replayed in real time)">
            <input required value={uri} onChange={(e) => setUri(e.target.value)} placeholder="rtsp://192.168.1.50:554/stream1" />
          </Field>
          <Field label="Checkpoint">
            <select value={cp} onChange={(e) => setCp(e.target.value)}>
              <option value="">(none)</option>
              {ev.checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </Field>
          <button className="btn btn-primary" disabled={busy}>Create &amp; configure</button>
        </form>
      </Modal>
    </>
  );
}

// ------------------------------------------------------------------ results
function LiveResults({ ev }: { ev: EventT }) {
  const [cp, setCp] = useState<string>("");
  const res = useLoad(() => get<Results>(`/api/events/${ev.id}/results${cp ? `?checkpoint_id=${cp}` : ""}`), [ev.id, cp]);
  const [flash, setFlash] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [cat, setCat] = useState("");
  const connected = useLive([`event.${ev.id}.`], (m) => {
    if (m.topic.endsWith(".passage")) {
      const b = (m.data as { bib?: string }).bib;
      if (b) {
        setFlash(b);
        setTimeout(() => setFlash(null), 2500);
      }
      res.reload();
    }
  });
  const cats = useMemo(() => Array.from(new Set((res.data?.results || []).map((r) => r.category).filter(Boolean))) as string[], [res.data]);
  const rows = (res.data?.results || []).filter(
    (r) => (!cat || r.category === cat) && (!filter || r.bib.includes(filter.toUpperCase()) || (r.name || "").toLowerCase().includes(filter.toLowerCase())),
  );
  const splitCps = (res.data?.checkpoints || []).filter((c) => c.id !== res.data?.checkpoint?.id);
  return (
    <Card
      title={
        <span>
          {res.data?.checkpoint?.name ?? "Results"} <Badge tone={connected ? "ok" : "warn"}>{connected ? "live" : "offline"}</Badge>
        </span>
      }
      actions={
        <>
          <select value={cp} onChange={(e) => setCp(e.target.value)}>
            <option value="">Finish</option>
            {ev.checkpoints.filter((c) => !c.is_finish).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
          {cats.length > 0 && (
            <select value={cat} onChange={(e) => setCat(e.target.value)}>
              <option value="">All categories</option>
              {cats.map((c) => <option key={c}>{c}</option>)}
            </select>
          )}
          <input placeholder="Find bib / name" value={filter} onChange={(e) => setFilter(e.target.value)} />
          <button className="btn" onClick={() => download(`/api/events/${ev.id}/results.csv${cp ? `?checkpoint_id=${cp}` : ""}`)}>Export CSV</button>
        </>
      }
    >
      <Loading error={res.error} loading={res.loading && !res.data} />
      {res.data && res.data.needs_review > 0 && (
        <div className="alert alert-warn">
          {res.data.needs_review} passage(s) need review ({res.data.unidentified} unidentified). Check the Review tab before publishing.
        </div>
      )}
      {rows.length === 0 && res.data && <Empty>No finishers yet. Results appear here live as runners cross.</Empty>}
      <table className="table results">
        <thead>
          <tr>
            <th>#</th><th>Bib</th><th>Name</th><th>Cat.</th><th>Time</th>
            {splitCps.map((c) => <th key={c.id}>{c.name}</th>)}
            <th>Clock</th><th></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.passage_id} className={flash === r.bib ? "flash" : ""}>
              <td className="rank">{r.rank}</td>
              <td className="bib">{r.bib}{!r.registered && <span className="text-warn" title="not in start list"> *</span>}</td>
              <td>{r.name}{r.gender_rank ? <span className="muted small"> ({r.gender}{r.gender_rank})</span> : null}</td>
              <td>{r.category}{r.category_rank ? <span className="muted small"> #{r.category_rank}</span> : null}</td>
              <td className="mono strong">{r.elapsed_str || fmtClock(r.time)}</td>
              {splitCps.map((c) => <td key={c.id} className="mono muted">{fmtDuration(r.splits[String(c.id)]?.elapsed)}</td>)}
              <td className="mono muted small">{fmtClock(r.time, ev.timezone)}</td>
              <td>{!r.confirmed && <Badge tone="warn">check</Badge>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

// ------------------------------------------------------------------ review
function Review({ ev }: { ev: EventT }) {
  const [all, setAll] = useState(false);
  const list = useLoad(() => get<{ total: number; items: PassageT[] }>(`/api/events/${ev.id}/passages?limit=300${all ? "" : "&review=true"}`), [ev.id, all]);
  useLive([`event.${ev.id}.passage`], () => list.reload());
  const { run } = useAction();
  const [edit, setEdit] = useState<PassageT | null>(null);
  const [bib, setBib] = useState("");
  const act = async (p: PassageT, body: Record<string, unknown>, msg: string) => {
    await run(() => patch(`/api/passages/${p.id}`, body), msg);
    list.reload();
  };
  const [manualBib, setManualBib] = useState("");
  const [manualTime, setManualTime] = useState("");
  const [manualCp, setManualCp] = useState(String(ev.checkpoints.find((c) => c.is_finish)?.id ?? ""));
  const manual = async (e: FormEvent) => {
    e.preventDefault();
    const t = manualTime ? fromLocalInput(manualTime) : Date.now() / 1000;
    await run(() => post(`/api/events/${ev.id}/passages`, { bib: manualBib, time: t, checkpoint_id: manualCp ? Number(manualCp) : null }), "Manual passage recorded");
    setManualBib("");
    list.reload();
  };
  return (
    <div className="grid grid-side">
      <Card title={`${all ? "All passages" : "Needs review"} (${list.data?.total ?? 0})`} actions={<label className="row gap-s small"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> show all</label>}>
        <Loading error={list.error} />
        {list.data?.items.length === 0 && <Empty>Nothing to review.</Empty>}
        <div className="review-grid">
          {list.data?.items.map((p) => (
            <div key={p.id} className="review-item">
              {p.snapshot_url ? <img loading="lazy" src={withKey(p.snapshot_url)} alt="" /> : <div className="noimg">no image</div>}
              <div className="row between">
                <span className="bib">{p.bib ?? "?"}</span>
                <StatusBadge status={p.status} />
              </div>
              <div className="muted small">
                {fmtClock(p.time, ev.timezone)} · {ev.checkpoints.find((c) => c.id === p.checkpoint_id)?.name} · conf {(p.confidence * 100).toFixed(0)}%
              </div>
              <div className="row gap-s wrap">
                {p.bib && <button className="btn btn-small" onClick={() => act(p, { status: "verified" }, "Verified")}>✓ Correct</button>}
                <button className="btn btn-small" onClick={() => { setEdit(p); setBib(p.bib ?? ""); }}>Edit bib</button>
                <button className="btn btn-small btn-ghost" onClick={() => act(p, { status: "rejected" }, "Rejected")}>Reject</button>
              </div>
            </div>
          ))}
        </div>
      </Card>
      <Card title="Manual entry">
        <form className="stack" onSubmit={manual}>
          <input required placeholder="Bib" value={manualBib} onChange={(e) => setManualBib(e.target.value)} />
          <Field label="Time" hint="Empty = now">
            <input type="datetime-local" step="0.01" value={manualTime} onChange={(e) => setManualTime(e.target.value)} />
          </Field>
          <select value={manualCp} onChange={(e) => setManualCp(e.target.value)}>
            {ev.checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
          <button className="btn">Record passage</button>
        </form>
      </Card>
      <Modal open={!!edit} title="Correct bib" onClose={() => setEdit(null)}>
        {edit && (
          <form
            className="stack"
            onSubmit={async (e) => {
              e.preventDefault();
              await act(edit, { bib: bib || null }, "Bib corrected");
              setEdit(null);
            }}
          >
            {edit.snapshot_url && <img className="snap-large" src={withKey(edit.snapshot_url)} alt="" />}
            <input autoFocus value={bib} onChange={(e) => setBib(e.target.value)} placeholder="Bib" />
            <button className="btn btn-primary">Save</button>
          </form>
        )}
      </Modal>
    </div>
  );
}

// ------------------------------------------------------------------ runner
function RunnerLookup({ ev }: { ev: EventT }) {
  const [bib, setBib] = useState("");
  const [data, setData] = useState<{ bib: string; participant: Participant | null; passages: PassageT[]; tracks: TrackRec[] } | null>(null);
  const { busy, run } = useAction();
  const search = useCallback(
    async (e: FormEvent) => {
      e.preventDefault();
      const d = await run(() => get<typeof data>(`/api/events/${ev.id}/bibs/${encodeURIComponent(bib)}`));
      if (d) setData(d);
    },
    [bib, ev.id, run],
  );
  return (
    <div className="stack">
      <form className="row gap-s" onSubmit={search}>
        <input required placeholder="Bib number" value={bib} onChange={(e) => setBib(e.target.value)} />
        <button className="btn btn-primary" disabled={busy}>Look up</button>
      </form>
      {data && (
        <div className="grid grid-2">
          <Card title={`Bib ${data.bib}`}>
            {data.participant ? (
              <p>
                <b>{data.participant.name}</b> {data.participant.gender} {data.participant.category} {data.participant.club}
              </p>
            ) : (
              <p className="text-warn">Not in the start list</p>
            )}
            <h4>Passages</h4>
            {data.passages.length === 0 && <Empty>No passages.</Empty>}
            <table className="table">
              <tbody>
                {data.passages.map((p) => (
                  <tr key={p.id}>
                    <td>{ev.checkpoints.find((c) => c.id === p.checkpoint_id)?.name}</td>
                    <td className="mono">{fmtClock(p.time, ev.timezone)}</td>
                    <td className="mono">{ev.gun_time ? fmtDuration(p.time - ev.gun_time) : ""}</td>
                    <td><StatusBadge status={p.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <Card title="Sightings (tracked across frames)">
            {data.tracks.length === 0 && <Empty>No tracked sightings.</Empty>}
            {data.tracks.map((t) => (
              <div key={t.id} className="sighting">
                <Trajectory track={t} />
                <div className="small">
                  {fmtClock(t.first_seen, ev.timezone)} → {fmtClock(t.last_seen, ev.timezone)} · {t.n_frames} frames · {t.n_reads} reads ·{" "}
                  {t.confirmed ? <Badge tone="ok">confirmed</Badge> : <Badge tone="warn">unconfirmed</Badge>}
                  {t.speed_mps ? ` · ${(t.speed_mps * 3.6).toFixed(1)} km/h` : ""}
                </div>
                <div className="muted small">votes: {t.candidates.map((c) => `${c.bib} ${(c.share * 100).toFixed(0)}%`).join(", ")}</div>
              </div>
            ))}
          </Card>
        </div>
      )}
    </div>
  );
}

export function Trajectory({ track }: { track: TrackRec }) {
  const pts = track.trajectory;
  if (!pts.length) return null;
  return (
    <svg className="traj" viewBox="0 0 100 56" preserveAspectRatio="none">
      <rect x="0" y="0" width="100" height="56" fill="var(--bg-2)" />
      <polyline fill="none" stroke="var(--accent)" strokeWidth="0.8" points={pts.map((p) => `${p.x * 100},${p.y * 56}`).join(" ")} />
      <circle cx={pts[0].x * 100} cy={pts[0].y * 56} r="1.2" fill="#3bd16f" />
      <circle cx={pts[pts.length - 1].x * 100} cy={pts[pts.length - 1].y * 56} r="1.2" fill="#ff3b3b" />
    </svg>
  );
}
