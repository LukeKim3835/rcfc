import { useState } from "react";
import { api, type Photo, photoUrl } from "../api";

export function PhotoViewer({ photo, onClose }: { photo: Photo; onClose: () => void }) {
  const [deleting, setDeleting] = useState(false);
  const when = new Date(photo.created_at * 1000);

  const remove = async () => {
    if (!window.confirm("Delete this photo?")) return;
    setDeleting(true);
    try {
      await api(`/api/photos/${photo.id}`, { method: "DELETE" });
      onClose();
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="viewer" role="dialog" aria-modal="true">
      <div className="viewer-bar">
        <button onClick={onClose}>‹ Back</button>
        <span>#{photo.id}</span>
        <button className="danger" onClick={remove} disabled={deleting}>
          Delete
        </button>
      </div>
      {/* Long-press the image to save it to Photos (iOS) or download it (Android). */}
      <img src={photoUrl(photo.id)} alt={`Photo ${photo.id}`} />
      <dl className="meta">
        <dt>Taken</dt>
        <dd>{when.toLocaleString()}</dd>
        <dt>By</dt>
        <dd>{photo.trigger === "find" ? "Find My Cat" : "manual capture"}</dd>
        <dt>Camera</dt>
        <dd>
          {photo.camera}
          {photo.simulated ? " (simulation)" : ""}
        </dd>
        {photo.confidence != null && (
          <>
            <dt>Detection</dt>
            <dd>cat, confidence {photo.confidence.toFixed(2)}</dd>
          </>
        )}
        <dt>Size</dt>
        <dd>
          {photo.width} × {photo.height}
        </dd>
      </dl>
      <p className="muted small center">Long-press the photo to save it.</p>
    </div>
  );
}
