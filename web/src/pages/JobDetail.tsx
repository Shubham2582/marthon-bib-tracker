import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { get, Job, PassageT, post, TrackRec, withKey } from "../api";
import { Badge, Card, Empty, Loading, Progress, StatusBadge, Tabs, useAction } from "../components/ui";
import { download, fmtDate, fmtDuration, useInterval, useLive, useLoad } from "../util";
import { Trajectory } from "./EventDetail";

type BibRow = { bib: string | null; photos?: number; tracks?: number; best_confidence: number };
type Photo = { id: number; media: string; bib: string | null; confidence: number; url: string | null; raw_text: string | null };

export default function JobDetail() {
  const id = Number(useParams().id);
  const job = useLoad(() => get<Job>(`/api/jobs/${id}`), [id]);
  const active = job.data && (job.data.status === "running" || job.data.status === "queued");
  useLive([`job.${id}`], () => job.reload(), !!active);
  useInterval(() => job.reload(), active ? 3000 : null);
  const [tab, setTab] = useState<"bibs" | "video">("bibs");
  const { run } = useAction();
  if (!job.data) return <div className="page"><Loading error={job.error} loading={job.loading} /></div>;
  const j = job.data;
  const stats = j.stats as { photos?: number; videos?: number; bibs?: number; tags?: number; passages?: number };
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link to="/jobs" className="muted small">← Batch processing</Link>
          <h1>#{j.id} {j.name} <StatusBadge status={j.status} /></h1>
          <span className="muted small">{fmtDate(j.created_at)} · {j.kind} · {j.output_dir}</span>
        </div>
        <div className="row gap-s">
          {active && <button className="btn" onClick={() => run(() => post(`/api/jobs/${id}/cancel`), "Cancel requested")}>Cancel</button>}
          <button className="btn btn-primary" disabled={j.status !== "completed"} onClick={() => download(`/api/jobs/${id}/download`)}>Download results (.zip)</button>
        </div>
      </header>
      <Card>
        <div className="row gap wrap">
          <div style={{ flex: 1, minWidth: 240 }}>
            <Progress value={j.status === "completed" ? 1 : j.progress} />
            <div className="muted small">{j.processed}/{j.total} files · {j.message}</div>
          </div>
          <div className="stats">
            <div><b>{stats.photos ?? 0}</b><span>photos</span></div>
            <div><b>{stats.videos ?? 0}</b><span>videos</span></div>
            <div><b>{stats.bibs ?? "-"}</b><span>bibs</span></div>
            <div><b>{stats.passages ?? "-"}</b><span>passages</span></div>
          </div>
        </div>
        {j.error && <div className="alert alert-err">{j.error}</div>}
      </Card>
      {(stats.videos ?? 0) > 0 && (
        <Tabs value={tab} onChange={setTab} tabs={[{ id: "bibs", label: "Bib folders" }, { id: "video", label: "Video timing & tracks" }]} />
      )}
      {tab === "bibs" ? (
        <BibGallery jobId={id} version={`${j.status}:${j.processed}`} />
      ) : (
        <VideoResults jobId={id} version={`${j.status}:${j.processed}`} />
      )}
    </div>
  );
}

function BibGallery({ jobId, version }: { jobId: number; version: string }) {
  const [q, setQ] = useState("");
  // version changes as the job progresses -> list refreshes while processing
  const bibs = useLoad(() => get<BibRow[]>(`/api/jobs/${jobId}/bibs${q ? `?q=${encodeURIComponent(q)}` : ""}`), [jobId, q, version]);
  const [sel, setSel] = useState<string | null | undefined>(undefined);
  const photos = useLoad(
    () => (sel === undefined ? Promise.resolve([] as Photo[]) : get<Photo[]>(`/api/jobs/${jobId}/photos?${sel === null ? "unidentified=true" : `bib=${encodeURIComponent(sel)}`}`)),
    [jobId, sel, version],
  );
  const photoBibs = (bibs.data || []).filter((b) => b.photos !== undefined);
  return (
    <div className="grid grid-side-l">
      <Card title={`Bibs (${photoBibs.filter((b) => b.bib).length})`} actions={<input placeholder="Search" value={q} onChange={(e) => setQ(e.target.value)} />}>
        <Loading error={bibs.error} />
        {photoBibs.length === 0 && <Empty>No photos processed yet.</Empty>}
        <ul className="plain biblist">
          {photoBibs.map((b) => (
            <li key={b.bib ?? "_none"}>
              <button className={`linklike row between ${sel === b.bib ? "sel" : ""}`} onClick={() => setSel(b.bib)}>
                <span className="bib">{b.bib ?? "Unidentified"}</span>
                <span className="muted small">{b.photos} photo{b.photos === 1 ? "" : "s"}</span>
              </button>
            </li>
          ))}
        </ul>
      </Card>
      <Card title={sel === undefined ? "Select a bib" : sel === null ? "Unidentified photos" : `Bib ${sel}`}>
        {sel !== undefined && <Loading error={photos.error} loading={photos.loading} />}
        <div className="gallery">
          {photos.data?.map((p) => (
            <a key={p.id} href={withKey(p.url)} target="_blank" rel="noreferrer" className="thumb">
              {p.url ? <img loading="lazy" src={withKey(p.url)} alt={p.media} /> : <div className="noimg">{p.raw_text || "unreadable"}</div>}
              <span className="small ellipsis">{p.media}</span>
              {p.bib && <span className="muted small">{(p.confidence * 100).toFixed(0)}%</span>}
            </a>
          ))}
        </div>
      </Card>
    </div>
  );
}

function VideoResults({ jobId, version }: { jobId: number; version: string }) {
  const passages = useLoad(() => get<PassageT[]>(`/api/jobs/${jobId}/passages`), [jobId, version]);
  const tracks = useLoad(() => get<TrackRec[]>(`/api/jobs/${jobId}/tracks`), [jobId, version]);
  const prim = (passages.data || []).filter((p) => ["auto", "verified", "corrected", "manual"].includes(p.status));
  let rank = 0;
  return (
    <div className="grid grid-2">
      <Card title="Passages (in crossing order)">
        <Loading error={passages.error} />
        {prim.length === 0 && <Empty>No passages.</Empty>}
        <table className="table">
          <thead><tr><th>#</th><th>Bib</th><th>Video time</th><th>Clock</th><th></th></tr></thead>
          <tbody>
            {prim.map((p) => (
              <tr key={p.id}>
                <td>{p.bib ? ++rank : ""}</td>
                <td className="bib">{p.bib ?? "unidentified"}</td>
                <td className="mono">{fmtDuration(p.media_time ?? 0)}</td>
                <td className="mono muted small">{new Date(p.time * 1000).toISOString().slice(11, 22)}</td>
                <td>{p.confirmed ? <Badge tone="ok">ok</Badge> : <Badge tone="warn">check</Badge>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <Card title={`Tracked runners (${tracks.data?.length ?? 0})`}>
        <div className="track-grid">
          {tracks.data?.map((t) => (
            <div key={t.id} className="sighting">
              {t.snapshot_url && <img loading="lazy" src={withKey(t.snapshot_url)} alt="" />}
              <Trajectory track={t} />
              <div className="row between">
                <span className="bib">{t.bib ?? "?"}</span>
                {t.confirmed ? <Badge tone="ok">confirmed</Badge> : <Badge tone="warn">unconfirmed</Badge>}
              </div>
              <div className="muted small">
                {fmtDuration(t.first_pts)} → {fmtDuration(t.last_pts)} · {t.n_frames} frames · {t.n_reads} reads
                {t.speed_mps ? ` · ${(t.speed_mps * 3.6).toFixed(1)} km/h` : ""}
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
