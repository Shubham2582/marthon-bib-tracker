import { FormEvent, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { EventT, get, post } from "../api";
import { Empty, Field, Loading, Modal, useAction } from "../components/ui";
import { fmtDate, fromLocalInput, useLoad } from "../util";

export default function Events() {
  const events = useLoad(() => get<EventT[]>("/api/events"), []);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10));
  const [gun, setGun] = useState("");
  const [tz, setTz] = useState(Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC");
  const { busy, run } = useAction();
  const nav = useNavigate();

  const create = async (e: FormEvent) => {
    e.preventDefault();
    const ev = await run(() => post<EventT>("/api/events", { name, date, timezone: tz, gun_time: fromLocalInput(gun) }), "Event created");
    if (ev) nav(`/events/${ev.id}`);
  };

  return (
    <div className="page">
      <header className="page-head">
        <h1>Events &amp; Timing</h1>
        <button className="btn btn-primary" onClick={() => setOpen(true)}>
          New event
        </button>
      </header>
      <Loading error={events.error} loading={events.loading && !events.data} />
      {events.data?.length === 0 && (
        <Empty>
          Create an event to register runners, set up finish/checkpoint cameras and publish live rankings.
        </Empty>
      )}
      <div className="grid grid-3">
        {events.data?.map((e) => (
          <Link key={e.id} to={`/events/${e.id}`} className="card card-link">
            <h3>{e.name}</h3>
            <p className="muted">{e.date}</p>
            <div className="row gap wrap small">
              <span>{e.participants} runners</span>
              <span>{e.checkpoints.length} checkpoints</span>
              <span>{e.cameras} cameras</span>
              <span>{e.passages} passages</span>
            </div>
            <p className="muted small">{e.gun_time ? `Gun: ${fmtDate(e.gun_time)}` : "Gun time not set"}</p>
          </Link>
        ))}
      </div>
      <Modal open={open} title="New event" onClose={() => setOpen(false)}>
        <form onSubmit={create} className="stack">
          <Field label="Name">
            <input required value={name} onChange={(e) => setName(e.target.value)} placeholder="City Marathon 2026" />
          </Field>
          <div className="grid grid-2">
            <Field label="Date">
              <input type="date" value={date} onChange={(e) => setDate(e.target.value)} />
            </Field>
            <Field label="Timezone">
              <input value={tz} onChange={(e) => setTz(e.target.value)} />
            </Field>
          </div>
          <Field label="Gun time (optional)" hint="You can also press 'Fire gun' on race day.">
            <input type="datetime-local" step="0.01" value={gun} onChange={(e) => setGun(e.target.value)} />
          </Field>
          <p className="muted small">
            A "Finish" checkpoint is created automatically. Add intermediate checkpoints afterwards for split times.
          </p>
          <button className="btn btn-primary" disabled={busy}>
            Create
          </button>
        </form>
      </Modal>
    </div>
  );
}
