import { useState } from "react";
import { EventT, get, upload } from "../api";
import { Badge, Card, Empty, Field, useAction } from "../components/ui";
import { useLoad } from "../util";

type Result = {
  strategy: string;
  elapsed_ms: number;
  bibs: string[];
  persons: number;
  reads: { bib: string | null; raw: string; ocr_score: number; quality: number; confidence: number; in_start_list: boolean; source: string }[];
  annotated_jpeg_base64: string | null;
};

export default function QuickTest() {
  const events = useLoad(() => get<EventT[]>("/api/events"), []);
  const [eventId, setEventId] = useState("");
  const [res, setRes] = useState<Result | null>(null);
  const { busy, run } = useAction();
  const go = async (f: File | undefined) => {
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const r = await run(() => upload<Result>(`/api/recognize${eventId ? `?event_id=${eventId}` : ""}`, fd));
    if (r) setRes(r);
  };
  return (
    <div className="page">
      <header className="page-head"><h1>Quick test</h1></header>
      <p className="muted">Check recognition on a single photo or video frame - useful to validate camera placement and settings before race day.</p>
      <div className="grid grid-side">
        <Card title="Result">
          {!res && <Empty>Choose an image.</Empty>}
          {res?.annotated_jpeg_base64 && <img className="live" src={`data:image/jpeg;base64,${res.annotated_jpeg_base64}`} alt="annotated" />}
        </Card>
        <div className="stack">
          <Card title="Input">
            <Field label="Use start list of event">
              <select value={eventId} onChange={(e) => setEventId(e.target.value)}>
                <option value="">(none)</option>
                {events.data?.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
              </select>
            </Field>
            <input type="file" accept="image/*" disabled={busy} onChange={(e) => { go(e.target.files?.[0]); e.target.value = ""; }} />
            {busy && <p className="muted">Recognising…</p>}
          </Card>
          {res && (
            <Card title={`Bibs: ${res.bibs.join(", ") || "none"}`}>
              <p className="muted small">{res.strategy} · {res.persons} people · {res.elapsed_ms} ms</p>
              <table className="table small">
                <thead><tr><th>Bib</th><th>Raw OCR</th><th>Score</th><th>Quality</th></tr></thead>
                <tbody>
                  {res.reads.map((r, i) => (
                    <tr key={i}>
                      <td className="bib">{r.bib ?? "-"} {r.in_start_list && <Badge tone="ok">listed</Badge>}</td>
                      <td className="mono">{r.raw}</td>
                      <td>{(r.ocr_score * 100).toFixed(0)}%</td>
                      <td>{(r.quality * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
