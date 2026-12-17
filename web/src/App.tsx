import { useEffect, useState } from "react";
import { AuthError, getToken, type Photo, setToken } from "./api";
import { FindScreen } from "./screens/Find";
import { GalleryScreen } from "./screens/Gallery";
import { LiveScreen } from "./screens/Live";
import { LoginScreen } from "./screens/Login";
import { PhotoViewer } from "./screens/PhotoViewer";
import { StatusScreen } from "./screens/Status";
import { useLive } from "./useLive";

type Tab = "live" | "find" | "gallery" | "status";

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "live", label: "Live", icon: "◉" },
  { id: "find", label: "Find", icon: "⌖" },
  { id: "gallery", label: "Photos", icon: "▦" },
  { id: "status", label: "Status", icon: "≡" },
];

export function App() {
  const [token, setTokenState] = useState(getToken());
  const [tab, setTab] = useState<Tab>("find");
  const [viewing, setViewing] = useState<Photo | null>(null);
  const [toast, setToast] = useState<{ text: string; photo?: Photo } | null>(null);
  const live = useLive(token);

  const logout = () => {
    setToken(null);
    setTokenState(null);
  };

  // A wrong token anywhere sends you back to the login screen.
  useEffect(() => {
    const onReject = (e: PromiseRejectionEvent) => {
      if (e.reason instanceof AuthError) logout();
    };
    window.addEventListener("unhandledrejection", onReject);
    return () => window.removeEventListener("unhandledrejection", onReject);
  }, []);

  // New photos and stops pop up as a toast on every screen.
  useEffect(
    () =>
      live.subscribe((e) => {
        if (e.type === "photo") {
          setToast({ text: e.photo.trigger === "find" ? "Found the cat! New photo" : "Photo saved", photo: e.photo });
        } else if (e.type === "stopped" && e.standstill_ms != null) {
          setToast({ text: `Stopped (${Math.round(e.standstill_ms)} ms to standstill)` });
        } else if (e.type === "fault") {
          setToast({ text: `Arm fault: ${e.message}` });
        }
      }),
    [live],
  );
  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 4000);
    return () => window.clearTimeout(t);
  }, [toast]);

  if (!token) {
    return <LoginScreen onLogin={(t) => (setToken(t), setTokenState(t))} />;
  }

  const s = live.status;
  const moving = s?.arm.state === "moving" || s?.job?.state === "running";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className={`dot ${live.connected ? "ok" : "bad"}`} title={live.connected ? "connected" : "offline"} />
          <span>RCFC</span>
          {s && <span className="badge">{s.arm.physical ? "REAL ARM" : "SIM"}</span>}
          {s && <span className="badge subtle">{s.mode.replace("_", " ")}</span>}
        </div>
        <button className={`stop ${moving ? "armed" : ""}`} onClick={live.stop} aria-label="Stop the arm">
          STOP
        </button>
      </header>

      {!live.connected && <div className="banner">Not connected to the robot. Retrying…</div>}
      {s?.arm.fault && <div className="banner fault">Fault: {s.arm.fault.message} (see Status)</div>}
      {/* The header above (with STOP) stays visible on every screen, also over photos. */}

      <div className="stage">
        <main className="content">
          {tab === "live" && <LiveScreen status={s} />}
          {tab === "find" && <FindScreen live={live} onOpenPhoto={setViewing} />}
          {tab === "gallery" && <GalleryScreen live={live} onOpen={setViewing} />}
          {tab === "status" && <StatusScreen status={s} connected={live.connected} onLogout={logout} />}
        </main>

        {toast && (
          <button
            className="toast"
            onClick={() => {
              if (toast.photo) setViewing(toast.photo);
              setToast(null);
            }}
          >
            {toast.text}
          </button>
        )}

        {viewing && <PhotoViewer photo={viewing} onClose={() => setViewing(null)} />}
      </div>

      <nav className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
            <span className="icon">{t.icon}</span>
            {t.label}
          </button>
        ))}
      </nav>
    </div>
  );
}
