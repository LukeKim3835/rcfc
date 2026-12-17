import { useCallback, useEffect, useState } from "react";
import { api, type Photo, photoUrl } from "../api";
import type { Live } from "../useLive";

const PAGE = 60;

export function GalleryScreen({ live, onOpen }: { live: Live; onOpen: (p: Photo) => void }) {
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async (before?: number) => {
    setLoading(true);
    try {
      const page = await api<Photo[]>(`/api/photos?limit=${PAGE}${before ? `&before_id=${before}` : ""}`);
      setPhotos((old) => (before ? [...old, ...page] : page));
      setMore(page.length === PAGE);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Keep the grid live: new photos appear at the top, deleted ones disappear.
  useEffect(
    () =>
      live.subscribe((e) => {
        if (e.type === "photo") setPhotos((old) => [e.photo, ...old.filter((p) => p.id !== e.photo.id)]);
        if (e.type === "photo_deleted") setPhotos((old) => old.filter((p) => p.id !== e.id));
      }),
    [live],
  );

  if (!loading && photos.length === 0) {
    return <p className="empty">No photos yet. Use Find or take one from the live view.</p>;
  }

  return (
    <section>
      <div className="grid">
        {photos.map((p) => (
          <button key={p.id} className="thumb" onClick={() => onOpen(p)}>
            <img src={photoUrl(p.id)} alt={`Photo ${p.id}`} loading="lazy" />
            {p.trigger === "find" && <span className="corner">🐱</span>}
          </button>
        ))}
      </div>
      {more && (
        <div className="actions">
          <button onClick={() => load(photos[photos.length - 1]?.id)} disabled={loading}>
            Load more
          </button>
        </div>
      )}
    </section>
  );
}
