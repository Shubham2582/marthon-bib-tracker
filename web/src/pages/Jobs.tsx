import { DragEvent, FormEvent, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { del, EventT, get, Job, post, upload } from "../api";
import GeometryEditor from "../components/GeometryEditor";
import { Card, confirmAction, Empty, Field, Loading, Modal, Progress, StatusBadge, useAction } from "../components/ui";
import { fmtDate, fromLocalInput, useInterval, useLoad } from "../util";

const MEDIA = /\.(jpe?g|png|bmp|webp|tiff?|mp4|mov|avi|mkv|m4v|mts|m2ts|ts|webm|wmv|flv|mpe?g|zip)$/i;

export default function Jobs() {
  const jobs = useLoad(() => get<Job[]>("/api/jobs?limit=200"), []);
  const [params, setParams] = useSearchParams();
  const active = jobs.data?.some((j) => j.status === "running" || j.status === "queued");
  useInterval(() => jobs.reload(), active ? 2000 : 10000);
  const { run } = useAction();
  return (
    <div className="page">
      <header className="page-head">
        <h1>Batch processing</h1>
        <button className="btn btn-primary" onClick={() => setParams({ new: "1" })}>New batch</button>
      </header>
      <p className="muted">
        Process photo folders or race videos offline. Output: one folder per bib (photos are linked into every bib folder they appear in), an
        <code> _unidentified</code> folder, CSV indexes and - for videos - timed passages and tracks.
      </p>
      <Loading error={jobs.error} loading={jobs.loading && !jobs.data} />
      {jobs.data?.length === 0 && <Empty>No jobs yet.</Empty>}
      {!!jobs.data?.length && (
        <Card>
          <table className="table">
            <thead><tr><th>Job</th><th>Type</th><th>Status</th><th>Progress</th><th>Created</th><th></th></tr></thead>
            <tbody>
              {jobs.data.map((j) => (
                <tr key={j.id}>
                  <td><Link to={`/jobs/${j.id}`}>#{j.id} {j.name}</Link><div className="muted small ellipsis">{j.message}</div></td>
                  <td>{j.kind}</td>
                  <td><StatusBadge status={j.status} />{j.error && <div className="text-err small ellipsis" title={j.error}>{j.error}</div>}</td>
                  <td style={{ minWidth: 160 }}>
                    <Progress value={j.status === "completed" ? 1 : j.progress} />
                    <span className="muted small">{j.processed}/{j.total}</span>
                  </td>
                  <td className="muted small">{fmtDate(j.created_at)}</td>
                  <td className="right">
                    {(j.status === "running" || j.status === "queued") && (
                      <button className="btn btn-small" onClick={async () => { await run(() => post(`/api/jobs/${j.id}/cancel`), "Cancel requested"); jobs.reload(); }}>Cancel</button>
                    )}
                    {(j.status === "failed" || j.status === "cancelled") && (
                      <button className="btn btn-small" onClick={async () => { await run(() => post(`/api/jobs/${j.id}/retry`), "Re-queued"); jobs.reload(); }}>Retry</button>
                    )}
                    {!(j.status === "running") && (
                      <button className="btn btn-small btn-ghost" onClick={async () => { if (confirmAction(`Delete job #${j.id} and its output files?`)) { await run(() => del(`/api/jobs/${j.id}?purge_output=true`)); jobs.reload(); } }}>Delete</button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      <NewJob open={params.get("new") === "1"} onClose={() => setParams({})} onCreated={() => jobs.reload()} />
    </div>
  );
}

function NewJob({ open, onClose, onCreated }: { open: boolean; onClose: () => void; onCreated: () => void }) {
  const events = useLoad(() => get<EventT[]>("/api/events"), [open]);
  const inbox = useLoad(() => get<{ path: string; name: string; is_dir: boolean }[]>("/api/inbox"), [open]);
  const [files, setFiles] = useState<File[]>([]);
  const [serverPath, setServerPath] = useState("");
  const [source, setSource] = useState<"upload" | "server">("upload");
  const [eventId, setEventId] = useState("");
  const [cpId, setCpId] = useState("");
  const [name, setName] = useState("");
  const [clock, setClock] = useState("");
  const [workers, setWorkers] = useState(2);
  const [geo, setGeo] = useState<{ line?: { p1: [number, number]; p2: [number, number]; direction: "any" | "positive" | "negative" } | null }>({});
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [pct, setPct] = useState<number | null>(null);
  const [drag, setDrag] = useState(false);
  const { busy, run } = useAction();
  const nav = useNavigate();
  const ev = events.data?.find((e) => String(e.id) === eventId);
  const video = files.find((f) => /\.(mp4|mov|avi|mkv|m4v|mts|ts|webm|wmv|mpe?g)$/i.test(f.name));
  const hasVideo = !!video || /\.(mp4|mov|avi|mkv|m4v|mts|ts|webm|wmv|mpe?g)$/i.test(serverPath);

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    const ok = Array.from(list).filter((f) => MEDIA.test(f.name));
    setFiles((f) => [...f, ...ok]);
    const v = ok.find((f) => /\.(mp4|mov|webm|m4v)$/i.test(f.name));
    if (v) grabFrame(v);
  };
  const grabFrame = (f: File) => {
    const url = URL.createObjectURL(f);
    const vid = document.createElement("video");
    vid.muted = true;
    vid.src = url;
    vid.onloadeddata = () => { vid.currentTime = Math.min(1, vid.duration / 2); };
    vid.onseeked = () => {
      const c = document.createElement("canvas");
      c.width = vid.videoWidth;
      c.height = vid.videoHeight;
      c.getContext("2d")?.drawImage(vid, 0, 0);
      setFrameUrl(c.toDataURL("image/jpeg", 0.8));
      URL.revokeObjectURL(url);
    };
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    addFiles(e.dataTransfer.files);
  };
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    await run(async () => {
      let input = serverPath;
      if (source === "upload") {
        if (!files.length) throw new Error("Add photos or videos first");
        const fd = new FormData();
        files.forEach((f) => fd.append("files", f, f.name));
        setPct(0);
        const up = await upload<{ batch: string }>("/api/uploads", fd, setPct);
        input = up.batch;
      }
      if (!input) throw new Error("Choose an input");
      const job = await post<Job>("/api/jobs", {
        name, inputs: [input], event_id: eventId ? Number(eventId) : null, checkpoint_id: cpId ? Number(cpId) : null,
        clock_start: fromLocalInput(clock), geometry: geo.line ? geo : {}, workers,
      });
      onCreated();
      onClose();
      setFiles([]);
      nav(`/jobs/${job.id}`);
    }, "Job queued");
    setPct(null);
  };
  return (
    <Modal open={open} title="New batch" onClose={onClose} wide>
      <form className="stack" onSubmit={submit}>
        <div className="seg">
          <button type="button" className={source === "upload" ? "active" : ""} onClick={() => setSource("upload")}>Upload files</button>
          <button type="button" className={source === "server" ? "active" : ""} onClick={() => setSource("server")}>Folder on server</button>
        </div>
        {source === "upload" ? (
          <div
            className={`drop ${drag ? "drag" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={onDrop}
          >
            <p>Drop photos, videos or .zip archives here</p>
            <input type="file" multiple accept="image/*,video/*,.zip" onChange={(e) => addFiles(e.target.files)} />
            {files.length > 0 && (
              <p className="small">
                {files.length} file(s), {(files.reduce((a, f) => a + f.size, 0) / 1e6).toFixed(1)} MB{" "}
                <button type="button" className="linklike" onClick={() => setFiles([])}>clear</button>
              </p>
            )}
            {pct !== null && <Progress value={pct} />}
          </div>
        ) : (
          <Field label="Server folder or file" hint="Large batches: copy files into the server's inbox folder and pick them here (no upload needed).">
            <select value={serverPath} onChange={(e) => setServerPath(e.target.value)}>
              <option value="">Choose…</option>
              {inbox.data?.map((i) => <option key={i.path} value={i.path}>{i.is_dir ? "📁 " : ""}{i.name}</option>)}
            </select>
          </Field>
        )}
        <div className="grid grid-3">
          <Field label="Job name"><input value={name} onChange={(e) => setName(e.target.value)} placeholder="optional" /></Field>
          <Field label="Event (start list)" hint="Linking an event uses its start list for much better accuracy.">
            <select value={eventId} onChange={(e) => { setEventId(e.target.value); setCpId(""); }}>
              <option value="">(none)</option>
              {events.data?.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
            </select>
          </Field>
          <Field label="Parallel workers"><input type="number" min={1} max={16} value={workers} onChange={(e) => setWorkers(Number(e.target.value))} /></Field>
        </div>
        {hasVideo && (
          <Card title="Video timing (optional)">
            <div className="grid grid-2">
              <Field label="Checkpoint">
                <select value={cpId} onChange={(e) => setCpId(e.target.value)} disabled={!ev}>
                  <option value="">(none)</option>
                  {ev?.checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                </select>
              </Field>
              <Field label="Recording start (local time)" hint="Wall-clock time of the first frame. Default: the event's gun time.">
                <input type="datetime-local" step="0.01" value={clock} onChange={(e) => setClock(e.target.value)} />
              </Field>
            </div>
            <p className="muted small">Draw a timing line to time runners where they cross it; without one each runner is timed at their clearest view.</p>
            <GeometryEditor imageUrl={frameUrl} value={geo} onChange={(g) => setGeo({ line: g.line ?? null })} />
          </Card>
        )}
        <button className="btn btn-primary" disabled={busy}>{busy ? "Working…" : "Start processing"}</button>
      </form>
    </Modal>
  );
}
