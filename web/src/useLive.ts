// WebSocket connection to /ws: live status (5 per second), events, and the fast Stop path.
// Reconnects with backoff; the status is considered stale after 2 s without a message.

import { useCallback, useEffect, useRef, useState } from "react";
import { post, type ServerEvent, type Status, withToken } from "./api";

export interface Live {
  status: Status | null;
  connected: boolean;
  stop: () => void;
  subscribe: (fn: (e: ServerEvent) => void) => () => void;
}

export function useLive(token: string | null): Live {
  const [status, setStatus] = useState<Status | null>(null);
  const [connected, setConnected] = useState(false);
  const socket = useRef<WebSocket | null>(null);
  const listeners = useRef(new Set<(e: ServerEvent) => void>());
  const lastMessage = useRef(0);

  useEffect(() => {
    if (!token) return;
    let closed = false;
    let retry = 0;
    let timer: number | undefined;

    const open = () => {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}${withToken("/ws")}`);
      socket.current = ws;
      ws.onopen = () => {
        retry = 0;
      };
      ws.onmessage = (msg) => {
        lastMessage.current = Date.now();
        setConnected(true);
        const event = JSON.parse(msg.data as string) as ServerEvent;
        if (event.type === "status") setStatus(event.status);
        listeners.current.forEach((fn) => fn(event));
      };
      ws.onclose = () => {
        socket.current = null;
        setConnected(false);
        if (closed) return;
        retry = Math.min(retry + 1, 5);
        timer = window.setTimeout(open, 300 * 2 ** retry);
      };
      ws.onerror = () => ws.close();
    };
    open();

    // Mark the connection lost if messages stop (e.g. Wi-Fi drop without a close).
    const watchdog = window.setInterval(() => {
      if (Date.now() - lastMessage.current > 2000) setConnected(false);
    }, 500);

    // iOS suspends background tabs: reconnect at once when the app comes back.
    const onVisible = () => {
      if (document.visibilityState === "visible" && !socket.current) {
        window.clearTimeout(timer);
        open();
      }
    };
    document.addEventListener("visibilitychange", onVisible);

    return () => {
      closed = true;
      window.clearTimeout(timer);
      window.clearInterval(watchdog);
      document.removeEventListener("visibilitychange", onVisible);
      socket.current?.close();
    };
  }, [token]);

  // Stop goes over the WebSocket (fastest). If the server hasn't confirmed it within
  // 300 ms (socket half-dead, e.g. after a Wi-Fi hiccup), it is sent again over HTTP.
  // Stop is idempotent on the server.
  const stop = useCallback(() => {
    const ws = socket.current;
    let confirmed = false;
    const off = (() => {
      const fn = (e: ServerEvent) => {
        if (e.type === "stop") confirmed = true;
      };
      listeners.current.add(fn);
      return () => listeners.current.delete(fn);
    })();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "stop" }));
      window.setTimeout(() => {
        off();
        if (!confirmed) post("/api/stop").catch(() => undefined);
      }, 300);
    } else {
      off();
      post("/api/stop").catch(() => undefined);
    }
    if (navigator.vibrate) navigator.vibrate(60);
  }, []);

  const subscribe = useCallback((fn: (e: ServerEvent) => void) => {
    listeners.current.add(fn);
    return () => {
      listeners.current.delete(fn);
    };
  }, []);

  return { status, connected, stop, subscribe };
}
