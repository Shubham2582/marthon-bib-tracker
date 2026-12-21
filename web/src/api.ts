// Typed API client. All errors surface as ApiError with the server's message.

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export function apiKey(): string {
  return localStorage.getItem("bibtrack.apiKey") || "";
}

export function setApiKey(k: string) {
  if (k) localStorage.setItem("bibtrack.apiKey", k);
  else localStorage.removeItem("bibtrack.apiKey");
}

/** Append the API key to URLs used in <img src> / downloads / websockets. */
export function withKey(url: string | null | undefined): string {
  if (!url) return "";
  const k = apiKey();
  if (!k) return url;
  return url + (url.includes("?") ? "&" : "?") + "key=" + encodeURIComponent(k);
}

function detail(body: unknown): string {
  if (!body || typeof body !== "object") return String(body ?? "");
  const d = (body as { detail?: unknown }).detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d))
    return d
      .map((e: { loc?: unknown[]; msg?: string }) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`)
      .join("; ");
  return JSON.stringify(body);
}

export async function api<T = unknown>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const k = apiKey();
  if (k) headers.set("X-API-Key", k);
  let body = init.body;
  if (init.json !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(init.json);
  }
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers, body });
  } catch {
    throw new ApiError(0, "Server unreachable - check that BibTrack is running");
  }
  if (res.status === 204) return undefined as T;
  const ct = res.headers.get("content-type") || "";
  const payload = ct.includes("application/json") ? await res.json().catch(() => null) : await res.text();
  if (!res.ok) throw new ApiError(res.status, detail(payload) || res.statusText);
  return payload as T;
}

export const get = <T,>(p: string) => api<T>(p);
export const post = <T,>(p: string, json?: unknown) => api<T>(p, { method: "POST", json: json ?? {} });
export const patch = <T,>(p: string, json: unknown) => api<T>(p, { method: "PATCH", json });
export const del = (p: string) => api(p, { method: "DELETE" });

export async function upload<T>(
  path: string,
  form: FormData,
  onProgress?: (fraction: number) => void,
): Promise<T> {
  // XHR for upload progress (fetch has no upload progress events)
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    const k = apiKey();
    if (k) xhr.setRequestHeader("X-API-Key", k);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.onload = () => {
      let body: unknown = xhr.responseText;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* text */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as T);
      else reject(new ApiError(xhr.status, detail(body) || xhr.statusText));
    };
    xhr.onerror = () => reject(new ApiError(0, "Upload failed - connection lost"));
    xhr.send(form);
  });
}

// ------------------------------------------------------------------ types
export interface Checkpoint {
  id: number;
  event_id: number;
  name: string;
  order: number;
  distance_m: number | null;
  is_finish: boolean;
}
export interface EventT {
  id: number;
  name: string;
  date: string | null;
  timezone: string;
  gun_time: number | null;
  pipeline: Record<string, unknown>;
  participants: number;
  cameras: number;
  passages: number;
  checkpoints: Checkpoint[];
}
export interface Participant {
  id: number;
  bib: string;
  name: string | null;
  gender: string | null;
  category: string | null;
  club: string | null;
  wave_start: number | null;
}
export interface LineCfg {
  p1: [number, number];
  p2: [number, number];
  direction: "any" | "positive" | "negative";
  tolerance?: number;
}
export interface Geometry {
  line?: LineCfg | null;
  calibration?: { image_points: [number, number][]; world_points: [number, number][] } | null;
  roi?: [number, number][] | null;
  anchor?: "bottom" | "center";
}
export interface CameraRuntime {
  state: string;
  error: string | null;
  frames_processed: number;
  processing_fps: number;
  avg_latency_ms: number | null;
  passages: number;
  active_tracks: number;
  session: string;
  source: { state: string; read_fps: number; reconnects: number; width: number; height: number; error: string | null } | null;
}
export interface Camera {
  id: number;
  event_id: number;
  checkpoint_id: number | null;
  name: string;
  source_uri: string;
  enabled: boolean;
  autostart: boolean;
  max_fps: number;
  geometry: Geometry;
  pipeline: Record<string, unknown>;
  clock_offset: number;
  record_snapshots: boolean;
  runtime: CameraRuntime | null;
  recent_passages?: PassageT[];
}
export interface PassageT {
  id: number;
  event_id: number | null;
  checkpoint_id: number | null;
  camera_id: number | null;
  job_id?: number | null;
  bib: string | null;
  time: number;
  media_time?: number | null;
  confidence: number;
  confirmed: boolean;
  status: string;
  mode?: string;
  snapshot_url?: string | null;
  note?: string | null;
}
export interface ResultRow {
  rank: number;
  bib: string;
  name: string | null;
  gender: string | null;
  gender_rank?: number;
  category: string | null;
  category_rank?: number;
  club: string | null;
  registered: boolean;
  time: number;
  elapsed: number | null;
  elapsed_str: string;
  confidence: number;
  confirmed: boolean;
  status: string;
  passage_id: number;
  snapshot_url: string | null;
  splits: Record<string, { checkpoint: string; time: number; elapsed: number | null }>;
}
export interface Results {
  event: { id: number; name: string; gun_time: number | null };
  checkpoint: { id: number; name: string } | null;
  checkpoints: { id: number; name: string; order: number; distance_m: number | null }[];
  results: ResultRow[];
  unidentified: number;
  needs_review: number;
}
export interface Job {
  id: number;
  event_id: number | null;
  checkpoint_id: number | null;
  name: string;
  kind: string;
  status: string;
  inputs: string[];
  options: Record<string, unknown>;
  output_dir: string | null;
  total: number;
  processed: number;
  progress: number;
  message: string | null;
  error: string | null;
  stats: Record<string, unknown>;
  attempts: number;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
}
export interface SystemInfo {
  version: string;
  models: Record<string, { available: boolean; path?: string | null; configured?: string | null; engine?: string }>;
  auto_strategy: string | null;
  providers: string[];
  streams: CameraRuntime[];
  workers: number;
  data_dir: string;
  inbox_dir: string;
  auth: boolean;
}
export interface TrackRec {
  id: number;
  track_key: number;
  bib: string | null;
  confidence: number;
  confirmed: boolean;
  first_seen: number;
  last_seen: number;
  first_pts: number;
  last_pts: number;
  crossing_time: number | null;
  n_frames: number;
  n_reads: number;
  speed_mps: number | null;
  candidates: { bib: string; weight: number; share: number; count: number }[];
  trajectory: { t: number; pts: number; x: number; y: number; wx: number | null; wy: number | null }[];
  snapshot_url: string | null;
  media?: string | null;
  camera_id?: number | null;
}
