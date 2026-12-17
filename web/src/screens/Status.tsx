import { useState } from "react";
import { ApiError, post, type Status } from "../api";

const deg = (rad: number) => `${((rad * 180) / Math.PI).toFixed(1)}°`;

export function StatusScreen({
  status,
  connected,
  onLogout,
}: {
  status: Status | null;
  connected: boolean;
  onLogout: () => void;
}) {
  const [message, setMessage] = useState<string | null>(null);

  const run = async (path: string, done: string) => {
    setMessage(null);
    try {
      await post(path);
      setMessage(done);
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "Request failed");
    }
  };

  if (!status) return <p className="empty">{connected ? "Loading…" : "Waiting for the robot…"}</p>;
  const { arm, policy, job, camera, last_stop: stop } = status;

  return (
    <section className="status">
      <h2>Arm</h2>
      <dl className="meta">
        <dt>State</dt>
        <dd className={`state ${arm.state}`}>{arm.state}</dd>
        <dt>Backend</dt>
        <dd>
          {arm.backend} {arm.physical ? "(real arm)" : "(simulated)"}
        </dd>
        <dt>Mode</dt>
        <dd>
          {status.mode} · speed limit {Math.round(policy.velocity_scale * 100)} %
          {policy.play_allowed ? "" : " · no play"}
        </dd>
        {arm.fault && (
          <>
            <dt>Fault</dt>
            <dd className="error">
              {arm.fault.code}: {arm.fault.message}
            </dd>
          </>
        )}
      </dl>
      {arm.joints_rad && (
        <table className="joints">
          <tbody>
            {Object.entries(arm.joints_rad).map(([name, q]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>{deg(q)}</td>
                <td className="muted">{q.toFixed(3)} rad</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="actions row">
        <button onClick={() => run("/api/ready-pose", "Moving to the ready pose")}>Ready pose</button>
        <button onClick={() => run("/api/clear-fault", "Fault cleared (the arm did not move)")} disabled={!arm.fault}>
          Clear fault
        </button>
      </div>
      {message && <p className="note">{message}</p>}

      <h2>Last stop</h2>
      {stop ? (
        <p>
          {new Date((stop.time ?? 0) * 1000).toLocaleTimeString()} via {stop.source}: command {stop.command_ms.toFixed(1)} ms
          {stop.standstill_ms != null ? `, standstill ${stop.standstill_ms.toFixed(0)} ms` : ""}
        </p>
      ) : (
        <p className="muted">No stop yet.</p>
      )}

      <h2>Job</h2>
      <p>{job ? `${job.name}: ${job.state}${job.message ? ` (${job.message})` : ""}` : "None"}</p>

      <h2>Camera</h2>
      <p>
        {camera.name}
        {camera.simulated ? " (simulation)" : ""} · {camera.fps.toFixed(1)} fps
        {camera.error ? ` · error: ${camera.error}` : ""}
      </p>

      <h2>App</h2>
      <p>
        {connected ? "Connected" : "Offline"} · server up {Math.round(status.uptime_s / 60)} min · {status.photos} photos
      </p>
      <div className="actions">
        <button className="subtle" onClick={onLogout}>
          Log out (forget token)
        </button>
      </div>
    </section>
  );
}
