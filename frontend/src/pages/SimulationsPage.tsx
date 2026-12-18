/**
 * @file pages/SimulationsPage.tsx
 * @description Persistent SPH Simulation History & Playback Inspector. Lists all
 * queued, running, and completed HDF5 simulations from SQLite and mounts the full
 * 3D RealSphTimelineScene + solver logs for any selected job.
 */

import { useEffect, useState } from "react";
import { api } from "../api/client";
import { RealSphTimelineScene } from "../components/RealSphTimelineScene";
import type { SphTimeline } from "../types/impacttrace";

export function SimulationsPage() {
  const [jobs, setJobs] = useState<any[]>([]);
  const [selectedJob, setSelectedJob] = useState<any | null>(null);
  const [timeline, setTimeline] = useState<SphTimeline | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadJobs = () => {
    api.listSphJobs().then(setJobs).catch(() => {});
  };

  useEffect(() => {
    loadJobs();
    const id = window.setInterval(loadJobs, 2500);
    return () => window.clearInterval(id);
  }, []);

  const inspectJob = async (jobId: string) => {
    setError(null);
    setTimeline(null);
    try {
      const detail = await api.getSphJob(jobId);
      setSelectedJob(detail);
      if (detail.has_timeline) {
        const tl = await api.getSphTimeline(jobId);
        setTimeline(tl.timeline);
      }
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
      <div className="panel">
        <div className="panel-title">
          <span>Managed SPH Simulation Jobs &amp; HDF5 Archives ({jobs.length})</span>
          <button className="btn btn-secondary" onClick={loadJobs}>
            Refresh Queue
          </button>
        </div>

        {error && <div className="error-box" style={{ marginBottom: "0.75rem" }}>{error}</div>}

        {jobs.length === 0 ? (
          <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>
            No SPH simulations submitted yet. Go to <strong>Planetary Sandbox</strong> and click{" "}
            <strong>Run Physical Simulation</strong> to evolve a real collision.
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Job ID</th>
                <th>Solver</th>
                <th>State</th>
                <th>Progress</th>
                <th>Particles</th>
                <th>Snapshots</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.job_id}>
                  <td>{j.experiment_title}</td>
                  <td className="mono" style={{ fontSize: "0.75rem" }}>{String(j.job_id).slice(0, 8)}</td>
                  <td className="mono" style={{ fontSize: "0.76rem" }}>{j.solver_id}</td>
                  <td>
                    <span
                      className={`badge ${
                        j.state === "succeeded"
                          ? "badge-supported"
                          : j.state === "failed"
                          ? "badge-unsupported"
                          : "badge-limited"
                      }`}
                    >
                      {j.state}
                    </span>
                  </td>
                  <td>{(j.progress * 100).toFixed(0)}%</td>
                  <td>{j.bundle?.total_particles?.toLocaleString() ?? "-"}</td>
                  <td>{j.snapshot_count || 0}</td>
                  <td>
                    <button className="btn btn-secondary" onClick={() => inspectJob(j.job_id)}>
                      Inspect Playback
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {selectedJob && (
        <div className="panel">
          <h3 className="panel-title">
            <span>SPH Playback &amp; Post-Impact Particle Analysis: {selectedJob.job.experiment_title}</span>
            {selectedJob.result && (
              <span style={{ color: "#38bdf8", fontSize: "0.85rem" }}>{selectedJob.result.collision_regime}</span>
            )}
          </h3>
          {timeline ? (
            <RealSphTimelineScene
              timeline={timeline}
              solverLabel={selectedJob.job.simulation_plan?.solver_label || selectedJob.job.solver_id}
            />
          ) : (
            <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>
              Waiting for simulation snapshots to finish...
            </div>
          )}

          {selectedJob.job.logs?.length > 0 && (
            <div className="log-terminal" style={{ marginTop: "0.85rem" }}>
              {selectedJob.job.logs.map((line: string, idx: number) => (
                <div key={idx}>{line}</div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
