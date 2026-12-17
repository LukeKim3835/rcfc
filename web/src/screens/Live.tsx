import { useState } from "react";
import { ApiError, post, type Photo, type Status, withToken } from "../api";

/** MJPEG live view. Mounted only while visible, so a hidden screen holds no stream. */
export function LiveView({ status }: { status: Status | null }) {
  const [key, setKey] = useState(0);
  const [failed, setFailed] = useState(false);
  return (
    <div className="liveview">
      <img
        key={key}
        src={withToken(`/stream.mjpg?n=${key}`)}
        alt="Live camera view"
        onError={() => setFailed(true)}
        onLoad={() => setFailed(false)}
      />
      {status?.camera.simulated && <span className="overlay-tag">SIMULATION</span>}
      {failed && (
        <button className="overlay-retry" onClick={() => (setFailed(false), setKey(key + 1))}>
          Stream lost. Tap to reconnect
        </button>
      )}
    </div>
  );
}

export function LiveScreen({ status }: { status: Status | null }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const capture = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const photo = await post<Photo>("/api/capture");
      setMessage(`Saved photo #${photo.id}`);
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "Capture failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section>
      <LiveView status={status} />
      <div className="actions">
        <button className="primary big" onClick={capture} disabled={busy}>
          📸 Take photo
        </button>
      </div>
      {message && <p className="note">{message}</p>}
      {status && (
        <p className="muted small">
          {status.camera.name} · {status.camera.fps.toFixed(0)} fps
          {status.camera.renderer ? ` · ${status.camera.renderer} render` : ""}
          {status.camera.error ? ` · camera error: ${status.camera.error}` : ""}
        </p>
      )}
    </section>
  );
}
