/**
 * @file api/client.ts
 * @description Centralized HTTP client for all /api/v1/* FastAPI endpoints.
 * Handles JSON serialization, structured backend error envelopes, planet templates,
 * custom profiles, ML predictions, async SPH jobs, timeline frames, and Impact Atlas.
 */

const API_BASE = "/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = data?.message || data?.detail || `HTTP ${res.status}`;
    const err = new Error(msg) as Error & { envelope?: unknown };
    err.envelope = data;
    throw err;
  }
  return data as T;
}

export const api = {
  health: () =>
    request<{
      status: string;
      components: number;
      models_registered: number;
      compute_backend?: "cuda" | "cpu";
      gpu_name?: string | null;
    }>("/health"),
  getSystemHardware: () =>
    request<import("../types/impacttrace").HardwareCapabilities>("/system/hardware"),
  listTemplates: () => request<import("../types/impacttrace").PlanetTemplate[]>("/templates"),
  instantiateTemplate: (templateId: string, useWoma = true) =>
    request<{
      profile: import("../types/impacttrace").BodyProfile;
      visualization: import("../types/impacttrace").PlanetVisualizationPayload;
    }>(`/templates/${templateId}/instantiate?use_woma_solver=${useWoma}`, { method: "POST" }),
  createProfile: (payload: Record<string, unknown>) =>
    request<{
      profile: import("../types/impacttrace").BodyProfile;
      visualization: import("../types/impacttrace").PlanetVisualizationPayload;
    }>("/profiles", { method: "POST", body: JSON.stringify(payload) }),
  listModels: () => request<{ models: unknown[]; datasets: unknown[] }>("/models"),
  predictCollision: (payload: Record<string, unknown>) =>
    request<import("../types/impacttrace").PredictionResponse>("/predictions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listAtlasCases: (params?: {
    domain?: string;
    evidence_category?: string;
    feasibility_level?: string;
    disposition?: string;
    launchable_only?: boolean;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.domain) qs.set("domain", params.domain);
    if (params?.evidence_category) qs.set("evidence_category", params.evidence_category);
    if (params?.feasibility_level) qs.set("feasibility_level", params.feasibility_level);
    if (params?.disposition) qs.set("disposition", params.disposition);
    if (params?.launchable_only) qs.set("launchable_only", "true");
    if (params?.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<import("../types/impacttrace").AtlasListResponse>(`/origins-library/cases${suffix}`);
  },
  getAtlasCase: (caseId: string) =>
    request<import("../types/impacttrace").AtlasCaseRecord>(`/origins-library/cases/${encodeURIComponent(caseId)}`),
  getAtlasLaunchConfig: (caseId: string) =>
    request<import("../types/impacttrace").AtlasLaunchConfigResponse>(
      `/origins-library/cases/${encodeURIComponent(caseId)}/launch-config`
    ),
  createExperiment: (payload: Record<string, unknown>) =>
    request<unknown>("/experiments", { method: "POST", body: JSON.stringify(payload) }),
  listExperiments: () => request<unknown[]>("/experiments"),
  compareExperiments: (experimentIds: string[]) =>
    request<unknown>("/experiments/compare", {
      method: "POST",
      body: JSON.stringify({ experiment_ids: experimentIds }),
    }),
  planSphJob: (payload: Record<string, unknown>) =>
    request<{ configuration: unknown; plan: import("../types/impacttrace").SimulationPlan }>(
      "/simulation-jobs/plan",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  submitSphJob: (payload: Record<string, unknown>) =>
    request<any>("/simulation-jobs", { method: "POST", body: JSON.stringify(payload) }),
  listSphJobs: () => request<any[]>("/simulation-jobs"),
  getSphJob: (jobId: string) => request<any>(`/jobs/${jobId}`),
  getSphTimeline: (jobId: string) =>
    request<{ job_id: string; solver_id: string; timeline: import("../types/impacttrace").SphTimeline }>(
      `/jobs/${jobId}/timeline`
    ),
  getSphTimelineManifest: (jobId: string) =>
    request<{ job_id: string; solver_id: string; manifest: import("../types/impacttrace").SphTimelineManifest }>(
      `/jobs/${jobId}/timeline/manifest`
    ),
  getSphTimelineFrame: (jobId: string, frameIdx: number) =>
    request<{ job_id: string; frame: import("../types/impacttrace").SphTimelineFrame }>(
      `/jobs/${jobId}/timeline/frames/${frameIdx}`
    ),
  saveJobAsExperiment: (jobId: string, title?: string) =>
    request<any>(
      `/jobs/${jobId}/save-experiment${title ? `?title=${encodeURIComponent(title)}` : ""}`,
      { method: "POST" }
    ),
  cancelSphJob: (jobId: string) =>
    request<any>(`/jobs/${jobId}/cancel`, { method: "POST" }),
  streamJobEvents: (
    jobId: string,
    onEvent: (ev: { state: string; progress: number; message: string; timestamp?: string }) => void,
    onError?: () => void
  ): (() => void) => {
    const es = new EventSource(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`);
    es.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data);
        onEvent(parsed);
      } catch {
        // ignore malformed heartbeat
      }
    };
    es.onerror = () => {
      es.close();
      onError?.();
    };
    return () => es.close();
  },
};
