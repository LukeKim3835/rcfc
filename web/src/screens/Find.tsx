import { useEffect, useState } from "react";
import { ApiError, api, type Job, type Photo, photoUrl, post } from "../api";
import type { Live } from "../useLive";
import { LiveView } from "./Live";

/** Find My Cat: one big button, live progress, the photo when it's found. */
export function FindScreen({ live, onOpenPhoto }: { live: Live; onOpenPhoto: (p: Photo) => void }) {
  const [error, setError] = useState<string | null>(null);
  const [found, setFound] = useState<Photo | null>(null);
  const job: Job | null = live.status?.job ?? null;
  const findJob = job?.name === "find" ? job : null;
  const running = job?.state === "running";

  // When a Find ends with a photo, load its metadata to show it here.
  useEffect(() => {
    const id = findJob?.state === "done" ? findJob.result.photo_id : undefined;
    if (id === undefined || found?.id === id) return;
    api<Photo>(`/api/photos/${id}`)
      .then(setFound)
      .catch(() => undefined);
  }, [findJob?.state, findJob?.result.photo_id, found?.id]);

  const start = async () => {
    setError(null);
    setFound(null);
    try {
      await post<Job>("/api/find");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not start");
    }
  };

  return (
    <section>
      <LiveView status={live.status} />
      <div className="actions">
        <button className="primary big" onClick={start} disabled={running || !live.connected}>
          {running ? "Searching…" : "🐱 Find my cat"}
        </button>
      </div>
      {error && <p className="note error">{error}</p>}
      {findJob && <FindProgress job={findJob} />}
      {found && findJob?.state === "done" && (
        <button className="result" onClick={() => onOpenPhoto(found)}>
          <img src={photoUrl(found.id)} alt="The cat" />
          <span>
            Found in {findJob.result.time_s?.toFixed(1)} s
            {found.simulated ? " (simulation)" : ""}. Tap to open.
          </span>
        </button>
      )}
    </section>
  );
}

function FindProgress({ job }: { job: Job }) {
  let text = job.message;
  let cls = "note";
  if (job.state === "done" && job.result.found === false) {
    text = `No cat found within ${job.result.time_s?.toFixed(0)} s.`;
    cls = "note warn";
  } else if (job.state === "done") {
    text = `Found! Centred to ${job.result.error_px?.toFixed(0)} px after ${job.result.aim_steps} aiming moves.`;
    cls = "note ok";
  } else if (job.state === "cancelled") {
    text = "Stopped.";
    cls = "note warn";
  } else if (job.state === "failed") {
    text = `Failed: ${job.message}`;
    cls = "note error";
  }
  return <p className={cls}>{text}</p>;
}
