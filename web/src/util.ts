import { useCallback, useEffect, useRef, useState } from "react";
import { withKey } from "./api";

export function fmtDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !isFinite(sec)) return "";
  const neg = sec < 0;
  sec = Math.abs(sec);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec - h * 3600 - m * 60;
  return `${neg ? "-" : ""}${h}:${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}

export function fmtClock(epoch: number | null | undefined, tz?: string): string {
  if (!epoch) return "";
  const d = new Date(epoch * 1000);
  try {
    return (
      d.toLocaleTimeString(undefined, { hour12: false, timeZone: tz && tz !== "UTC" ? tz : undefined }) +
      "." +
      String(Math.floor((epoch % 1) * 100)).padStart(2, "0")
    );
  } catch {
    return d.toISOString().slice(11, 22);
  }
}

export function fmtDate(epoch: number | null | undefined): string {
  return epoch ? new Date(epoch * 1000).toLocaleString() : "";
}

export function toLocalInput(epoch: number | null | undefined): string {
  if (!epoch) return "";
  const d = new Date(epoch * 1000);
  const off = d.getTimezoneOffset() * 60000;
  return new Date(d.getTime() - off).toISOString().slice(0, 23);
}

export function fromLocalInput(v: string): number | null {
  if (!v) return null;
  const t = new Date(v).getTime();
  return isNaN(t) ? null : t / 1000;
}

/** Load data with loading/error state and a reload() function. */
export function useLoad<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const seq = useRef(0);
  const reload = useCallback(async () => {
    const my = ++seq.current;
    setLoading(true);
    try {
      const d = await fn();
      if (my === seq.current) {
        setData(d);
        setError(null);
      }
    } catch (e) {
      if (my === seq.current) setError((e as Error).message);
    } finally {
      if (my === seq.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => {
    reload();
  }, [reload]);
  return { data, error, loading, reload, setData };
}

export function useInterval(fn: () => void, ms: number | null) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (ms === null) return;
    const id = setInterval(() => ref.current(), ms);
    return () => clearInterval(id);
  }, [ms]);
}

export interface LiveMsg {
  topic: string;
  ts: number;
  data: Record<string, unknown>;
}

/** WebSocket subscription with automatic reconnect (exponential backoff). */
export function useLive(topics: string[], onMessage: (m: LiveMsg) => void, enabled = true) {
  const handler = useRef(onMessage);
  handler.current = onMessage;
  const [connected, setConnected] = useState(false);
  const key = topics.join(",");
  useEffect(() => {
    if (!enabled) return;
    let ws: WebSocket | null = null;
    let stopped = false;
    let backoff = 1000;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(withKey(`${proto}://${location.host}/api/ws?topics=${encodeURIComponent(key)}`));
      ws.onopen = () => {
        setConnected(true);
        backoff = 1000;
      };
      ws.onmessage = (e) => {
        try {
          const m = JSON.parse(e.data) as LiveMsg;
          if (m.topic !== "ping") handler.current(m);
        } catch {
          /* ignore malformed */
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (!stopped) {
          timer = setTimeout(connect, backoff);
          backoff = Math.min(backoff * 2, 15000);
        }
      };
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      ws?.close();
    };
  }, [key, enabled]);
  return connected;
}

export function download(url: string) {
  const a = document.createElement("a");
  a.href = withKey(url);
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}
