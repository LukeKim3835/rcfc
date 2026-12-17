// HTTP client for the rcfc backend (API reference: docs/APP.md).
//
// The token comes from the URL the server prints (?token=...) or from the login screen,
// and is kept in localStorage so a phone stays logged in across restarts.

const TOKEN_KEY = "rcfc.token";

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

/** Take ?token= from the address bar (QR code / printed URL), then remove it from the URL. */
export function adoptTokenFromUrl(): void {
  const url = new URL(window.location.href);
  const token = url.searchParams.get("token");
  if (token) {
    setToken(token);
    url.searchParams.delete("token");
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
  }
}

export class AuthError extends Error {}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(path, { ...init, headers });
  if (res.status === 401) throw new AuthError("wrong or missing token");
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // not JSON
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const post = <T>(path: string) => api<T>(path, { method: "POST" });

/** URL with the token as a query parameter, for <img> and WebSocket. */
export function withToken(path: string): string {
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(getToken() ?? "")}`;
}

export function photoUrl(id: number): string {
  return withToken(`/api/photos/${id}/image`);
}

// -- types (mirror rcfc.app.runtime.Runtime.status and rcfc.app.store.Photo) ------------

export interface Job {
  id: number;
  name: string;
  state: "running" | "done" | "failed" | "cancelled";
  started_at: number;
  message: string;
  result: {
    found?: boolean;
    photo_id?: number;
    time_s?: number;
    error_px?: number;
    aim_steps?: number;
    confidence?: number;
    detector?: string;
  };
}

export interface StopInfo {
  source: string;
  command_ms: number;
  standstill_ms?: number | null;
  time?: number;
}

export interface Status {
  mode: string;
  arm: {
    backend: string;
    physical: boolean;
    state: "disconnected" | "idle" | "moving" | "fault";
    joints_rad: Record<string, number> | null;
    fault: { code: string; message: string } | null;
  };
  policy: { motion_allowed: boolean; velocity_scale: number; play_allowed: boolean };
  job: Job | null;
  camera: { name: string; simulated: boolean; on_arm: boolean; fps: number; error: string | null; renderer?: string };
  photos: number;
  last_stop: StopInfo | null;
  uptime_s: number;
}

export interface Photo {
  id: number;
  created_at: number;
  filename: string;
  width: number;
  height: number;
  trigger: "manual" | "find";
  camera: string;
  simulated: boolean;
  confidence: number | null;
  bbox: number[] | null;
}

export type ServerEvent =
  | { type: "status"; status: Status }
  | { type: "job"; job: Job }
  | { type: "photo"; photo: Photo }
  | { type: "photo_deleted"; id: number }
  | ({ type: "stop" } & StopInfo)
  | ({ type: "stopped" } & StopInfo)
  | { type: "fault"; code: string; message: string }
  | { type: "fault_cleared" }
  | { type: "pong"; id?: number };
