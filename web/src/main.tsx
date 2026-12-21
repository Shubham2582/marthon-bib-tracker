import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { apiKey, get, setApiKey, SystemInfo } from "./api";
import { ToastProvider } from "./components/ui";
import Dashboard from "./pages/Dashboard";
import EventDetail from "./pages/EventDetail";
import Events from "./pages/Events";
import CameraPage from "./pages/CameraPage";
import JobDetail from "./pages/JobDetail";
import Jobs from "./pages/Jobs";
import QuickTest from "./pages/QuickTest";
import { useLoad } from "./util";
import "./styles.css";

function KeyPrompt() {
  const [k, setK] = useState(apiKey());
  return (
    <div className="center-screen">
      <form
        className="card narrow"
        onSubmit={(e) => {
          e.preventDefault();
          setApiKey(k.trim());
          location.reload();
        }}
      >
        <h2>BibTrack</h2>
        <p className="muted">This server requires an API key.</p>
        <input autoFocus type="password" value={k} onChange={(e) => setK(e.target.value)} placeholder="API key" />
        <button className="btn btn-primary" type="submit">
          Continue
        </button>
      </form>
    </div>
  );
}

function Shell() {
  const sys = useLoad(() => get<SystemInfo>("/api/system"), []);
  if (sys.error && /API key/i.test(sys.error)) return <KeyPrompt />;
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">BT</span>
          <div>
            <strong>BibTrack</strong>
            <small>{sys.data ? `v${sys.data.version}` : ""}</small>
          </div>
        </div>
        <nav>
          <NavLink to="/" end>
            Dashboard
          </NavLink>
          <NavLink to="/events">Events &amp; Timing</NavLink>
          <NavLink to="/jobs">Batch Processing</NavLink>
          <NavLink to="/test">Quick Test</NavLink>
        </nav>
        <div className="sidebar-foot">
          {sys.data && (
            <>
              <div>
                Mode: <b>{sys.data.auto_strategy ?? "no models"}</b>
              </div>
              <div>{sys.data.providers.includes("CUDAExecutionProvider") ? "GPU (CUDA)" : "CPU"}</div>
            </>
          )}
          {sys.error && <div className="text-err">API offline</div>}
          {apiKey() && (
            <button className="linklike" onClick={() => { setApiKey(""); location.reload(); }}>
              Sign out
            </button>
          )}
        </div>
      </aside>
      <main className="content">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/events" element={<Events />} />
          <Route path="/events/:id" element={<EventDetail />} />
          <Route path="/cameras/:id" element={<CameraPage />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/jobs/:id" element={<JobDetail />} />
          <Route path="/test" element={<QuickTest />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ToastProvider>
      <BrowserRouter>
        <Shell />
      </BrowserRouter>
    </ToastProvider>
  </StrictMode>,
);
