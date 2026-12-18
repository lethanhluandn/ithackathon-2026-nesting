// Client for the FastAPI backend (backend/app.py, port 8765).
import type { CheckResult, Instance, InstanceInfo, Output, SolveEvent } from "./types";

export const API_BASE = location.port === "8765" ? "" : "http://127.0.0.1:8765";

async function request<T>(path: string, body?: unknown): Promise<T> {
  const init: RequestInit = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const r = await fetch(API_BASE + path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => request<{ ok: boolean }>("/api/health"),
  test: (idx: number) => request<{ instance: Instance; info: InstanceInfo }>(`/api/tests/${idx}`),
  info: (inst: Instance) => request<InstanceInfo>("/api/instance/info", inst),
  // time_limit = Infinity -> sent as null = unlimited (JSON has no Infinity)
  solve: (instance: Instance, time_limit: number) =>
    request<{ job_id: string }>("/api/solve", { instance, time_limit: Number.isFinite(time_limit) ? time_limit : null }),
  stop: (job: string) => request<{ ok: boolean }>(`/api/jobs/${job}/stop`, {}),
  check: (instance: Instance, output: Output) => request<CheckResult>("/api/check", { instance, output }),
  save: (path: string, output: Output) => request<{ ok: boolean; path: string }>("/api/save", { path, output }),
};

/** Open the SSE stream of a solve run. Returns a function that closes the stream. */
export function streamJob(job: string, onEvent: (e: SolveEvent) => void, onLost: () => void): () => void {
  const es = new EventSource(`${API_BASE}/api/jobs/${job}/events`);
  let closed = false;
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data) as SolveEvent;
    if (ev.type === "done" || ev.type === "error") { closed = true; es.close(); }
    onEvent(ev);
  };
  es.onerror = () => { if (!closed) { closed = true; es.close(); onLost(); } };
  return () => { closed = true; es.close(); };
}
