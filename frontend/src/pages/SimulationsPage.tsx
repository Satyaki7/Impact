/**
 * @file pages/SimulationsPage.tsx
 * @description Persistent SPH Simulation Run Library & Playback Inspector. Provides
 * status filtering, search, side-by-side comparison (honestly marking absent metrics),
 * one-click Open in Sandbox, and full 3D RealSphTimelineScene playback.
 */

import { useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import { RealSphTimelineScene } from "../components/RealSphTimelineScene";
import type { SphTimeline } from "../types/impacttrace";

interface SimulationsPageProps {
  onOpenInSandbox?: (jobId: string) => void;
}

type StatusFilter = "all" | "running" | "succeeded" | "failed";

export function SimulationsPage({ onOpenInSandbox }: SimulationsPageProps) {
  const [jobs, setJobs] = useState<any[]>([]);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [search, setSearch] = useState("");
  const [selectedJob, setSelectedJob] = useState<any | null>(null);
  const [timeline, setTimeline] = useState<SphTimeline | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareDetails, setCompareDetails] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadJobs = () => {
    api.listSphJobs().then(setJobs).catch(() => {});
  };

  useEffect(() => {
    loadJobs();
    const id = window.setInterval(loadJobs, 3000);
    return () => window.clearInterval(id);
  }, []);

  const filteredJobs = useMemo(() => {
    return jobs.filter((j) => {
      if (statusFilter === "running" && !["queued", "assigned", "preparing", "running", "postprocessing"].includes(j.state)) {
        return false;
      }
      if (statusFilter === "succeeded" && j.state !== "succeeded") return false;
      if (statusFilter === "failed" && !["failed", "cancelled"].includes(j.state)) return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        const hay = `${j.experiment_title} ${j.job_id} ${j.solver_id} ${j.atlas_case_id || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [jobs, statusFilter, search]);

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

  const toggleCompare = (jobId: string) => {
    setCompareIds((prev) =>
      prev.includes(jobId) ? prev.filter((x) => x !== jobId) : [...prev.slice(-3), jobId]
    );
  };

  const handleCompare = async () => {
    if (compareIds.length < 2) return;
    setError(null);
    try {
      const details = await Promise.all(compareIds.map((id) => api.getSphJob(id)));
      setCompareDetails(details);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
      <div className="panel">
        <div className="panel-title" style={{ flexWrap: "wrap", gap: "0.75rem" }}>
          <span>Simulation Runs &amp; HDF5 Archives ({filteredJobs.length})</span>
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="text"
              className="input-field"
              placeholder="Search title, ID, case..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ width: 190, padding: "0.3rem 0.55rem", fontSize: "0.8rem" }}
            />
            {(["all", "running", "succeeded", "failed"] as StatusFilter[]).map((f) => (
              <button
                key={f}
                className={`chip-btn ${statusFilter === f ? "active" : ""}`}
                onClick={() => setStatusFilter(f)}
              >
                {f === "all" ? "All" : f === "running" ? "Active" : f === "succeeded" ? "Completed" : "Failed"}
              </button>
            ))}
            {compareIds.length >= 2 && (
              <button className="btn btn-primary" onClick={handleCompare}>
                Compare ({compareIds.length})
              </button>
            )}
            <button className="btn btn-secondary" onClick={loadJobs}>
              Refresh
            </button>
          </div>
        </div>

        {error && <div className="error-box" style={{ marginBottom: "0.75rem" }}>{error}</div>}

        {filteredJobs.length === 0 ? (
          <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>
            No matching SPH simulations found. Start a run in <strong>Planetary Sandbox</strong> or{" "}
            <strong>Impact Atlas</strong>.
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Cmp</th>
                <th>Experiment</th>
                <th>Solver</th>
                <th>State</th>
                <th>Progress</th>
                <th>Particles</th>
                <th>Snapshots</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredJobs.map((j) => (
                <tr key={j.job_id}>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Select ${j.experiment_title} for comparison`}
                      checked={compareIds.includes(j.job_id)}
                      onChange={() => toggleCompare(j.job_id)}
                    />
                  </td>
                  <td>
                    <div style={{ fontWeight: 500, color: "#e2e8f0" }}>{j.experiment_title}</div>
                    <div className="mono" style={{ fontSize: "0.7rem", color: "#64748b" }}>
                      {String(j.job_id).slice(0, 8)}
                      {j.atlas_case_id ? ` · ${j.atlas_case_id}` : ""}
                    </div>
                  </td>
                  <td className="mono" style={{ fontSize: "0.75rem" }}>{j.solver_id}</td>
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
                  <td className="mono">{(j.progress * 100).toFixed(0)}%</td>
                  <td className="mono">
                    {(j.metadata?.actual_particles_total ?? j.bundle?.total_particles)?.toLocaleString() ?? "Not provided"}
                  </td>
                  <td className="mono">{j.metadata?.total_snapshots ?? j.snapshot_count ?? "Not provided"}</td>
                  <td>
                    <div style={{ display: "flex", gap: "0.35rem" }}>
                      <button className="btn btn-secondary" onClick={() => inspectJob(j.job_id)}>
                        Replay
                      </button>
                      {onOpenInSandbox && (
                        <button className="btn btn-secondary" onClick={() => onOpenInSandbox(j.job_id)}>
                          Sandbox
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Side-by-Side Run Comparison (honestly marks absent fields as "Not provided") */}
      {compareDetails.length >= 2 && (
        <div className="panel">
          <div className="panel-title">
            <span>Side-by-Side Run Comparison ({compareDetails.length} runs)</span>
            <button className="btn btn-secondary" onClick={() => setCompareDetails([])}>
              Close
            </button>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Solver</th>
                <th>Particles</th>
                <th>Snapshots</th>
                <th>Regime</th>
                <th>Largest Remnant</th>
                <th>Bound Disk</th>
                <th>Escaping</th>
              </tr>
            </thead>
            <tbody>
              {compareDetails.map((d) => {
                const lr = d.result?.remnants?.[0];
                const disk = d.result?.debris?.bound_mass?.value;
                const esc = d.result?.debris?.unbound_escaping_mass?.value;
                return (
                  <tr key={d.job.job_id}>
                    <td>{d.job.experiment_title}</td>
                    <td className="mono" style={{ fontSize: "0.75rem" }}>{d.job.solver_id}</td>
                    <td className="mono">
                      {(d.job.metadata?.actual_particles_total ?? d.job.bundle?.total_particles)?.toLocaleString() ?? "Not provided"}
                    </td>
                    <td className="mono">{d.job.metadata?.total_snapshots ?? d.job.snapshot_count ?? "Not provided"}</td>
                    <td>{d.result?.collision_regime ?? "Not provided"}</td>
                    <td className="mono">{lr ? `${lr.mass.value.toFixed(4)} M⊕` : "Not provided"}</td>
                    <td className="mono">{disk != null ? `${disk.toFixed(4)} M⊕` : "Not provided"}</td>
                    <td className="mono">{esc != null ? `${esc.toFixed(4)} M⊕` : "Not provided"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {selectedJob && (
        <div className="panel">
          <h3 className="panel-title">
            <span>SPH Playback &amp; Post-Impact Analysis: {selectedJob.job.experiment_title}</span>
            {selectedJob.result && (
              <span style={{ color: "#36c5f0", fontSize: "0.85rem" }}>{selectedJob.result.collision_regime}</span>
            )}
          </h3>
          {timeline ? (
            <RealSphTimelineScene
              timeline={timeline}
              solverLabel={selectedJob.job.simulation_plan?.solver_label || selectedJob.job.solver_id}
              metadata={selectedJob.job.metadata ?? null}
              result={selectedJob.result ?? null}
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
