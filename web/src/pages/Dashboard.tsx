import { Link } from "react-router-dom";
import { EventT, get, Job, SystemInfo } from "../api";
import { Badge, Card, Empty, Loading, Progress, StatusBadge } from "../components/ui";
import { fmtDate, useInterval, useLoad } from "../util";

const MODEL_LABEL: Record<string, string> = {
  bib_detector: "Bib detector (YOLO)",
  digit_detector: "Digit reader (YOLO)",
  person_detector: "Person detector (YOLO)",
  text_ocr: "Text OCR (PP-OCR)",
};

const STRATEGY: Record<string, string> = {
  bib_model: "Trained bib detector + OCR ensemble",
  person_text: "Runner detection + torso text recognition (works for any bib design)",
  text: "Full-frame text recognition (no detector installed)",
};

export default function Dashboard() {
  const sys = useLoad(() => get<SystemInfo>("/api/system"), []);
  const jobs = useLoad(() => get<Job[]>("/api/jobs?limit=8"), []);
  const events = useLoad(() => get<EventT[]>("/api/events"), []);
  useInterval(() => {
    jobs.reload();
    sys.reload();
  }, 5000);

  return (
    <div className="page">
      <header className="page-head">
        <h1>Dashboard</h1>
      </header>
      <div className="grid grid-3">
        <Card title="Recognition engine">
          <Loading error={sys.error} loading={sys.loading && !sys.data} />
          {sys.data && (
            <>
              <p>
                {sys.data.auto_strategy ? (
                  <>
                    <Badge tone="ok">ready</Badge> {STRATEGY[sys.data.auto_strategy]}
                  </>
                ) : (
                  <Badge tone="err">no usable models</Badge>
                )}
              </p>
              <ul className="plain">
                {Object.entries(sys.data.models).map(([k, v]) => (
                  <li key={k} className="row between">
                    <span>{MODEL_LABEL[k] ?? k}</span>
                    {v.available ? <Badge tone="ok">installed</Badge> : <Badge tone="neutral">not installed</Badge>}
                  </li>
                ))}
              </ul>
              <p className="muted small">
                Compute: {sys.data.providers.filter((p) => p !== "CPUExecutionProvider").join(", ") || "CPU"} · Job workers: {sys.data.workers}
              </p>
            </>
          )}
        </Card>
        <Card title="Live cameras">
          {sys.data && sys.data.streams.length === 0 && <Empty>No camera running. Start one from an event's Cameras tab.</Empty>}
          <ul className="plain">
            {sys.data?.streams.map((s) => (
              <li key={s.session} className="row between">
                <span>
                  Camera #{(s as unknown as { camera_id: number }).camera_id} <StatusBadge status={s.state} />
                </span>
                <span className="muted small">
                  {s.processing_fps} fps · {s.passages} passages
                </span>
              </li>
            ))}
          </ul>
        </Card>
        <Card title="Events" actions={<Link className="btn btn-ghost" to="/events">All</Link>}>
          {events.data?.length === 0 && <Empty>No events yet.</Empty>}
          <ul className="plain">
            {events.data?.slice(0, 6).map((e) => (
              <li key={e.id} className="row between">
                <Link to={`/events/${e.id}`}>{e.name}</Link>
                <span className="muted small">
                  {e.participants} runners · {e.passages} passages
                </span>
              </li>
            ))}
          </ul>
        </Card>
      </div>
      <Card title="Recent batch jobs" actions={<Link className="btn btn-primary" to="/jobs?new=1">New batch</Link>}>
        {jobs.data?.length === 0 && <Empty>No jobs yet. Upload photos or a video to get bib-organised folders.</Empty>}
        <table className="table">
          <tbody>
            {jobs.data?.map((j) => (
              <tr key={j.id}>
                <td>
                  <Link to={`/jobs/${j.id}`}>#{j.id} {j.name}</Link>
                </td>
                <td>
                  <StatusBadge status={j.status} />
                </td>
                <td style={{ width: "30%" }}>
                  <Progress value={j.status === "completed" ? 1 : j.progress} />
                </td>
                <td className="muted small">{fmtDate(j.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
