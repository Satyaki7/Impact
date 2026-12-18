/**
 * @file pages/SandboxPage.tsx
 * @description Primary Planetary Sandbox workspace. Manages Target/Impactor planet
 * selection (templates, custom modal, or Impact Atlas case launch), collision speed/angle,
 * output fidelity (high/higher/research), async SPH job submission & polling,
 * Fast ML estimates, 3D playback viewport, and tabbed scientific inspector.
 */

import { useEffect, useState } from "react";
import { api } from "../api/client";
import { Collision3DScene } from "../components/Collision3DScene";
import { PlanetCard } from "../components/PlanetCard";
import { PreImpactPreviewScene, RealSphTimelineScene } from "../components/RealSphTimelineScene";
import type {
  AtlasLaunchConfigResponse,
  BodyProfile,
  FidelityTier,
  NormalizedImpactResult,
  PlanetTemplate,
  PlanetVisualizationPayload,
  PredictionResponse,
  SimulationPlan,
  SphTimeline,
} from "../types/impacttrace";

interface Props {
  initialAtlasLaunch?: AtlasLaunchConfigResponse | null;
}

type InspectorTab = "outcomes" | "diagnostics" | "interiors" | "logs";

export function SandboxPage({ initialAtlasLaunch }: Props) {
  const [templates, setTemplates] = useState<PlanetTemplate[]>([]);
  const [targetTplId, setTargetTplId] = useState("earth");
  const [impactorTplId, setImpactorTplId] = useState("theia");

  const [target, setTarget] = useState<BodyProfile | null>(null);
  const [targetViz, setTargetViz] = useState<PlanetVisualizationPayload | null>(null);
  const [impactor, setImpactor] = useState<BodyProfile | null>(null);
  const [impactorViz, setImpactorViz] = useState<PlanetVisualizationPayload | null>(null);

  // Clean experiment controls (no raw solver / particle count / ML model knobs!)
  const [experimentName, setExperimentName] = useState("Earth + Theia Giant Impact");
  const [speedVesc, setSpeedVesc] = useState(1.15);
  const [angleDeg, setAngleDeg] = useState(45.0);
  const [fidelity, setFidelity] = useState<FidelityTier>("high");
  const [plan, setPlan] = useState<SimulationPlan | null>(null);
  const [activeAtlasRef, setActiveAtlasRef] = useState<AtlasLaunchConfigResponse | null>(null);

  // Custom planet modal (only asks essential physical properties)
  const [showCustomModal, setShowCustomModal] = useState<"target" | "impactor" | null>(null);
  const [customName, setCustomName] = useState("Aurelia");
  const [customMass, setCustomMass] = useState(1.2);
  const [customIron, setCustomIron] = useState(0.3);
  const [customWater, setCustomWater] = useState(0.0);
  const [customSpin, setCustomSpin] = useState(0.0);

  // Active simulation / prediction state
  const [activeJob, setActiveJob] = useState<any | null>(null);
  const [sphResult, setSphResult] = useState<NormalizedImpactResult | null>(null);
  const [sphTimeline, setSphTimeline] = useState<SphTimeline | null>(null);
  const [mlPrediction, setMlPrediction] = useState<PredictionResponse | null>(null);
  const [viewMode, setViewMode] = useState<"preview" | "sph" | "ml">("preview");

  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("outcomes");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    api.listTemplates().then(setTemplates).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!initialAtlasLaunch) {
      setTargetTplId("earth");
      setImpactorTplId("theia");
      Promise.all([api.instantiateTemplate("earth"), api.instantiateTemplate("theia")])
        .then(([tRes, iRes]) => {
          setTarget(tRes.profile);
          setTargetViz(tRes.visualization);
          setImpactor(iRes.profile);
          setImpactorViz(iRes.visualization);
        })
        .catch((e) => setError(String(e)));
      return;
    }

    const r = initialAtlasLaunch.recipe;
    setActiveAtlasRef(initialAtlasLaunch);
    setSpeedVesc(r.speed_v_esc);
    setAngleDeg(r.impact_angle_deg);
    setFidelity(r.default_fidelity);
    setExperimentName(r.experiment_title);
    setNotice(null);
    setError(null);
    setTargetTplId(r.target_template_id ?? "__custom_target__");
    setImpactorTplId(r.impactor_template_id ?? "__custom_impactor__");

    const buildBody = (
      tplId: string | null | undefined,
      bodyName: string,
      mass: number,
      iron: number,
      water: number
    ) => {
      if (tplId) {
        return api.instantiateTemplate(tplId);
      }
      const silicate = Math.max(0.0, Number((1.0 - iron - water).toFixed(4)));
      return api.createProfile({
        name: bodyName,
        mass_earth: mass,
        iron_core_fraction: iron,
        silicate_mantle_fraction: silicate,
        water_mass_fraction: water,
        spin_fraction_critical: 0.0,
      });
    };

    Promise.all([
      buildBody(r.target_template_id, r.target_name, r.target_mass_earth, r.target_iron_fraction, r.target_water_fraction),
      buildBody(r.impactor_template_id, r.impactor_name, r.impactor_mass_earth, r.impactor_iron_fraction, r.impactor_water_fraction),
    ])
      .then(([tRes, iRes]) => {
        setTarget(tRes.profile);
        setTargetViz(tRes.visualization);
        setImpactor(iRes.profile);
        setImpactorViz(iRes.visualization);
        setViewMode("preview");
      })
      .catch((e) => setError(String(e)));
  }, [initialAtlasLaunch]);

  // Auto-refresh hardware compute plan (debounced 250ms, independent of experimentName typing)
  useEffect(() => {
    if (!target || !impactor) return;
    const timer = window.setTimeout(() => {
      api
        .planSphJob({
          experiment_title: `${target.name} + ${impactor.name}`,
          target_profile: target,
          impactor_profile: impactor,
          speed_v_esc: speedVesc,
          impact_angle_deg: angleDeg,
          fidelity,
        })
        .then((res) => setPlan(res.plan))
        .catch(() => {});
    }, 250);
    return () => window.clearTimeout(timer);
  }, [target?.profile_id, impactor?.profile_id, speedVesc, angleDeg, fidelity]);

  // Poll active async SPH simulation job until completion
  useEffect(() => {
    if (!activeJob) return;
    const terminal = ["succeeded", "failed", "cancelled"].includes(activeJob.state);
    if (terminal) return;

    const timer = window.setInterval(async () => {
      try {
        const detail = await api.getSphJob(activeJob.job_id);
        setActiveJob(detail.job);
        if (detail.job.state === "succeeded") {
          setRunning(false);
          setSphResult(detail.result);
          if (detail.has_timeline) {
            const tl = await api.getSphTimeline(activeJob.job_id);
            setSphTimeline(tl.timeline);
            setViewMode("sph");
            setInspectorTab("outcomes");
          }
        } else if (detail.job.state === "failed" || detail.job.state === "cancelled") {
          setRunning(false);
          if (detail.job.error_message) setError(detail.job.error_message);
        }
      } catch (e) {
        setRunning(false);
        setError((e as Error).message);
      }
    }, 800);

    return () => window.clearInterval(timer);
  }, [activeJob]);

  const handleSelectTemplate = async (slot: "target" | "impactor", tplId: string) => {
    setError(null);
    setNotice(null);
    try {
      const res = await api.instantiateTemplate(tplId);
      if (slot === "target") {
        setTargetTplId(tplId);
        setTarget(res.profile);
        setTargetViz(res.visualization);
      } else {
        setImpactorTplId(tplId);
        setImpactor(res.profile);
        setImpactorViz(res.visualization);
      }
      setViewMode("preview");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const handleBuildCustom = async () => {
    if (!showCustomModal) return;
    setError(null);
    const sil = Math.max(0, Number((1.0 - customIron - customWater).toFixed(4)));
    try {
      const res = await api.createProfile({
        name: customName,
        mass_earth: customMass,
        iron_core_fraction: customIron,
        silicate_mantle_fraction: sil,
        water_mass_fraction: customWater,
        spin_fraction_critical: customSpin,
      });
      if (showCustomModal === "target") {
        setTargetTplId("__custom_target__");
        setTarget(res.profile);
        setTargetViz(res.visualization);
      } else {
        setImpactorTplId("__custom_impactor__");
        setImpactor(res.profile);
        setImpactorViz(res.visualization);
      }
      setShowCustomModal(null);
      setViewMode("preview");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const handleRunSimulation = async () => {
    if (!target || !impactor) return;
    setError(null);
    setNotice(null);
    setRunning(true);
    setSphTimeline(null);
    setSphResult(null);
    setInspectorTab("logs");
    try {
      const job = await api.submitSphJob({
        experiment_title: experimentName || `${target.name} + ${impactor.name}`,
        target_profile: target,
        impactor_profile: impactor,
        speed_v_esc: speedVesc,
        impact_angle_deg: angleDeg,
        fidelity,
        atlas_case_id: activeAtlasRef?.case_id ?? null,
        atlas_record_version: activeAtlasRef?.record_version ?? null,
        mode: "auto_sph",
      });
      setActiveJob(job);
    } catch (e) {
      setRunning(false);
      setError((e as Error).message);
    }
  };

  const handleCancelSimulation = async () => {
    if (!activeJob) return;
    try {
      await api.cancelSphJob(activeJob.job_id);
      setNotice("Cancellation requested.");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const handleFastMlEstimate = async () => {
    if (!target || !impactor) return;
    setError(null);
    setNotice(null);
    setRunning(true);
    try {
      const res = await api.predictCollision({
        target_profile: target,
        impactor_profile: impactor,
        speed_value: speedVesc,
        speed_unit: "v_esc_mut",
        impact_angle_deg: angleDeg,
        preferred_model_id: null, // Always auto-selected by Compatibility Layer
      });
      setMlPrediction(res);
      setViewMode("ml");
      setInspectorTab("outcomes");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const activeResult: NormalizedImpactResult | null =
    viewMode === "sph" ? sphResult : viewMode === "ml" ? mlPrediction?.result ?? null : null;

  const targetTemplate = templates.find((t) => t.template_id === targetTplId);
  const impactorTemplate = templates.find((t) => t.template_id === impactorTplId);

  return (
    <div className="studio-layout">
      {/* Left Rail: Clean Physical Experiment Setup */}
      <aside className="studio-sidebar">
        <div className="panel">
          <h3 className="panel-title">Collision Experiment</h3>

          <div className="field-group">
            <label>Experiment Name</label>
            <input
              type="text"
              value={experimentName}
              onChange={(e) => setExperimentName(e.target.value)}
              placeholder="e.g., Earth + Theia Impact"
            />
          </div>

          <div className="field-group">
            <label>
              <span>Target Planet</span>
              <button className="link-btn" onClick={() => setShowCustomModal("target")}>
                + Custom
              </button>
            </label>
            <select value={targetTplId} onChange={(e) => handleSelectTemplate("target", e.target.value)}>
              {targetTplId === "__custom_target__" && target && (
                <option value="__custom_target__">
                  {target.name} ({target.total_mass.value} M⊕)
                </option>
              )}
              {templates.map((t) => (
                <option key={t.template_id} value={t.template_id}>
                  {t.name} ({t.request.mass_earth} M⊕)
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label>
              <span>Impactor Planet</span>
              <button className="link-btn" onClick={() => setShowCustomModal("impactor")}>
                + Custom
              </button>
            </label>
            <select value={impactorTplId} onChange={(e) => handleSelectTemplate("impactor", e.target.value)}>
              {impactorTplId === "__custom_impactor__" && impactor && (
                <option value="__custom_impactor__">
                  {impactor.name} ({impactor.total_mass.value} M⊕)
                </option>
              )}
              {templates.map((t) => (
                <option key={t.template_id} value={t.template_id}>
                  {t.name} ({t.request.mass_earth} M⊕)
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label>
              <span>Impact Velocity</span>
              <span className="mono">{speedVesc.toFixed(2)}× v_esc</span>
            </label>
            <input
              type="range"
              min={1.0}
              max={6.0}
              step={0.05}
              value={speedVesc}
              onChange={(e) => setSpeedVesc(parseFloat(e.target.value))}
            />
          </div>

          <div className="field-group">
            <label>
              <span>Impact Angle</span>
              <span className="mono">{angleDeg.toFixed(0)}°</span>
            </label>
            <input
              type="range"
              min={0}
              max={75}
              step={1}
              value={angleDeg}
              onChange={(e) => setAngleDeg(parseFloat(e.target.value))}
            />
          </div>

          <div className="field-group">
            <label>Output Cadence &amp; Fidelity</label>
            <div className="fidelity-pills">
              {(
                [
                  ["high", "High (30–36 snaps)"],
                  ["higher", "Higher (60–65 snaps)"],
                  ["research", "Research (90+ snaps)"],
                ] as const
              ).map(([fid, lbl]) => (
                <button
                  key={fid}
                  className={`chip-btn ${fidelity === fid ? "active" : ""}`}
                  onClick={() => setFidelity(fid)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {plan?.feasibility_status === "infeasible" && plan.infeasibility_reason && (
            <div className="error-box" style={{ marginTop: "0.5rem" }}>
              {plan.infeasibility_reason}
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", marginTop: "0.85rem" }}>
            <button
              className="btn btn-primary-lg"
              onClick={handleRunSimulation}
              disabled={running || !target || !impactor}
            >
              {running && activeJob ? `Simulating... ${(activeJob.progress * 100).toFixed(0)}%` : "Run Physical Simulation"}
            </button>

            {running && activeJob && (
              <button className="btn btn-secondary" onClick={handleCancelSimulation}>
                Cancel Simulation
              </button>
            )}

            <button
              className="btn btn-secondary"
              style={{ width: "100%" }}
              onClick={handleFastMlEstimate}
              disabled={running || !target || !impactor}
            >
              Fast ML Estimate
            </button>
          </div>

          {/* Live Simulation Progress Bar */}
          {activeJob && running && (
            <div style={{ marginTop: "0.85rem" }}>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.round(activeJob.progress * 100)}%` }} />
              </div>
            </div>
          )}

          {error && (
            <div className="error-box" style={{ marginTop: "0.75rem" }}>
              {error}
            </div>
          )}
          {notice && (
            <div className="notice-box" style={{ marginTop: "0.75rem" }}>
              {notice}
            </div>
          )}
        </div>
      </aside>

      {/* Main Right Area: Hero 3D Viewport + Clean Tabbed Inspector Drawer */}
      <section className="studio-main">
        {/* View Switcher if both SPH and ML have been run */}
        {(sphTimeline || mlPrediction) && (
          <div style={{ display: "flex", gap: "0.5rem", marginBottom: "0.6rem" }}>
            <button
              className={`chip-btn ${viewMode === "preview" ? "active" : ""}`}
              onClick={() => setViewMode("preview")}
            >
              Pre-Impact Setup
            </button>
            {sphTimeline && (
              <button
                className={`chip-btn ${viewMode === "sph" ? "active" : ""}`}
                onClick={() => setViewMode("sph")}
              >
                Actual SPH Playback ({sphTimeline.frame_count} snapshots)
              </button>
            )}
            {mlPrediction && (
              <button
                className={`chip-btn ${viewMode === "ml" ? "active" : ""}`}
                onClick={() => setViewMode("ml")}
              >
                Fast ML Schematic ({String(mlPrediction.result.provenance.model_id)})
              </button>
            )}
          </div>
        )}

        <div className="panel" style={{ padding: "0.85rem" }}>
          {viewMode === "sph" && sphTimeline ? (
            <RealSphTimelineScene
              timeline={sphTimeline}
              solverLabel={plan?.solver_label || "Multi-Core Planetary SPH v2"}
              metadata={activeJob?.metadata ?? null}
            />
          ) : viewMode === "ml" && mlPrediction ? (
            <Collision3DScene payload={mlPrediction.visualization} />
          ) : target && impactor ? (
            <PreImpactPreviewScene
              target={target}
              impactor={impactor}
              angleDeg={angleDeg}
              speedVesc={speedVesc}
            />
          ) : (
            <div className="studio-canvas" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
              Loading planetary templates...
            </div>
          )}
        </div>

        {/* Clean Collapsible/Tabbed Scientific Inspector */}
        <div className="panel" style={{ marginTop: "1rem" }}>
          <div className="inspector-tabs">
            {(
              [
                ["outcomes", "Remnants & Outcome"],
                ["diagnostics", "Physics & Conservation"],
                ["interiors", "Planet Interiors & Evidence"],
                ["logs", `Solver Logs (${activeJob?.logs?.length ?? 0})`],
              ] as [InspectorTab, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                className={`nav-tab ${inspectorTab === id ? "active" : ""}`}
                onClick={() => setInspectorTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {inspectorTab === "outcomes" && (
            <div style={{ marginTop: "0.85rem" }}>
              {activeResult ? (
                <div className="grid-2">
                  <div>
                    <div className="stat-row">
                      <span className="stat-label">Outcome Regime</span>
                      <span className="stat-value" style={{ color: "#38bdf8", fontWeight: 700 }}>
                        {activeResult.collision_regime}
                      </span>
                    </div>
                    <div className="stat-row">
                      <span className="stat-label">Computational Method</span>
                      <span className="stat-value">{activeResult.method}</span>
                    </div>
                    <div className="stat-row">
                      <span className="stat-label">Engine / Model</span>
                      <span className="stat-value">
                        {String(activeResult.provenance.solver_id || activeResult.provenance.model_id || "")}
                      </span>
                    </div>
                    {activeResult.debris && (
                      <>
                        <div className="stat-row">
                          <span className="stat-label">Debris / Ejecta Mass</span>
                          <span className="stat-value">
                            {activeResult.debris.total_mass.value.toFixed(4)} M⊕
                            {activeResult.debris.disk_mass != null
                              ? ` (disk ${activeResult.debris.disk_mass.value.toFixed(4)}, fallback ${
                                  activeResult.debris.fallback_mass?.value.toFixed(4) ?? "0"
                                }, escaping ${activeResult.debris.unbound_escaping_mass?.value.toFixed(4) ?? "0"})`
                              : activeResult.debris.bound_mass != null
                              ? ` (bound ${activeResult.debris.bound_mass.value.toFixed(4)}, escaping ${
                                  activeResult.debris.unbound_escaping_mass?.value.toFixed(4) ?? "0"
                                })`
                              : ""}
                          </span>
                        </div>
                        {activeResult.debris.roche_exterior_mass != null && activeResult.debris.roche_exterior_mass.value > 0 && (
                          <div className="stat-row">
                            <span className="stat-label">Roche-Exterior Disk</span>
                            <span className="stat-value">
                              {activeResult.debris.roche_exterior_mass.value.toFixed(5)} M⊕
                              {activeResult.debris.ida_canup_stewart_moon_mass_earth != null
                                ? ` · ICS analytic bound ~${activeResult.debris.ida_canup_stewart_moon_mass_earth.toFixed(4)} M⊕`
                                : ""}
                            </span>
                          </div>
                        )}
                      </>
                    )}
                    {activeResult.uncertainty_summary.note && (
                      <div className="notice-box" style={{ marginTop: "0.6rem" }}>
                        {activeResult.uncertainty_summary.note}
                      </div>
                    )}
                  </div>

                  <div>
                    <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.45rem", color: "#cbd5e1" }}>
                      Surviving Remnants ({activeResult.remnants.length})
                    </div>
                    {activeResult.remnants.map((rem) => (
                      <div key={rem.remnant_id} className="remnant-box">
                        <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                          <span>
                            {rem.label} ({rem.remnant_id})
                          </span>
                          <span className="mono">{rem.mass.value.toFixed(4)} M⊕</span>
                        </div>
                        <div style={{ fontSize: "0.78rem", color: "#94a3b8", marginTop: "0.2rem" }}>
                          {rem.particle_count != null && `${rem.particle_count.toLocaleString()} bound particles · `}
                          {rem.iron_mass_fraction != null && `Iron ${(rem.iron_mass_fraction * 100).toFixed(1)}% · `}
                          {rem.silicate_mass_fraction != null &&
                            `Silicate ${(rem.silicate_mass_fraction * 100).toFixed(1)}%`}
                          {rem.water_mass_fraction != null && ` · Water ${(rem.water_mass_fraction * 100).toFixed(1)}%`}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>
                  Run a physical SPH simulation (or fast ML estimate) to inspect emergent remnants, debris mass, and
                  material budgets.
                </div>
              )}
            </div>
          )}

          {inspectorTab === "diagnostics" && (
            <div style={{ marginTop: "0.85rem" }}>
              {activeResult ? (
                <div className="grid-2">
                  {Object.entries(activeResult.diagnostics).map(([key, diag]) => (
                    <div key={key} className="remnant-box">
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <strong style={{ fontSize: "0.82rem", textTransform: "capitalize" }}>
                          {key.replace(/_/g, " ")}
                        </strong>
                        <span
                          className={`badge ${
                            diag.status === "computed"
                              ? "badge-supported"
                              : diag.status === "approximate"
                              ? "badge-limited"
                              : "badge-unsupported"
                          }`}
                        >
                          {diag.status}
                        </span>
                      </div>
                      <div style={{ fontSize: "0.77rem", color: "#94a3b8", marginTop: "0.25rem" }}>{diag.note}</div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>No diagnostics yet.</div>
              )}
            </div>
          )}

          {inspectorTab === "interiors" && target && impactor && (
            <div style={{ marginTop: "0.85rem" }} className="grid-2">
              <div>
                <PlanetCard roleLabel="Target Body" profile={target} visualization={targetViz} />
                {targetTemplate && (
                  <div className="notice-box" style={{ marginTop: "0.6rem" }}>
                    <strong>Observed vs. Assumed ({targetTemplate.name}):</strong>
                    <ul style={{ margin: "0.3rem 0 0", paddingLeft: "1.1rem" }}>
                      {targetTemplate.observed_properties.slice(0, 3).map((o, idx) => (
                        <li key={idx}>
                          <em>Observed:</em> {o.name} = {o.value} ({o.source})
                        </li>
                      ))}
                      {targetTemplate.modelled_assumptions.slice(0, 2).map((a, idx) => (
                        <li key={`a-${idx}`}>
                          <em>Modelled:</em> {a}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
              <div>
                <PlanetCard roleLabel="Impactor Body" profile={impactor} visualization={impactorViz} />
                {impactorTemplate && (
                  <div className="notice-box" style={{ marginTop: "0.6rem" }}>
                    <strong>Observed vs. Assumed ({impactorTemplate.name}):</strong>
                    <ul style={{ margin: "0.3rem 0 0", paddingLeft: "1.1rem" }}>
                      {impactorTemplate.observed_properties.slice(0, 3).map((o, idx) => (
                        <li key={idx}>
                          <em>Observed:</em> {o.name} = {o.value} ({o.source})
                        </li>
                      ))}
                      {impactorTemplate.modelled_assumptions.slice(0, 2).map((a, idx) => (
                        <li key={`a-${idx}`}>
                          <em>Modelled:</em> {a}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {inspectorTab === "logs" && (
            <div className="log-terminal" style={{ marginTop: "0.85rem" }}>
              {activeJob?.logs?.length ? (
                activeJob.logs.map((line: string, i: number) => <div key={i}>{line}</div>)
              ) : (
                <div style={{ color: "#64748b" }}>
                  No active simulation logs yet. Click &ldquo;Run Physical Simulation&rdquo; to stream live particle,
                  snapshot, temperature, and conservation logs.
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Clean Custom Planet Modal */}
      {showCustomModal && (
        <div className="modal-backdrop" onClick={() => setShowCustomModal(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3 className="panel-title">
              <span>Create Custom {showCustomModal === "target" ? "Target" : "Impactor"} Planet</span>
              <button className="link-btn" onClick={() => setShowCustomModal(null)}>
                Close
              </button>
            </h3>
            <p style={{ fontSize: "0.8rem", color: "#94a3b8", marginTop: 0 }}>
              Specify only core physical properties; ImpactTrace automatically calculates radius, density, interior
              layers, EOS configuration, and SPH particles.
            </p>
            <div className="field-group">
              <label>Planet Name</label>
              <input type="text" value={customName} onChange={(e) => setCustomName(e.target.value)} />
            </div>
            <div className="field-group">
              <label>
                <span>Mass</span>
                <span className="mono">{customMass.toFixed(2)} M⊕</span>
              </label>
              <input
                type="range"
                min={0.02}
                max={10.0}
                step={0.02}
                value={customMass}
                onChange={(e) => setCustomMass(parseFloat(e.target.value))}
              />
            </div>
            <div className="field-group">
              <label>
                <span>Iron Core Fraction</span>
                <span className="mono">{(customIron * 100).toFixed(0)}%</span>
              </label>
              <input
                type="range"
                min={0.05}
                max={0.85}
                step={0.05}
                value={customIron}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setCustomIron(v);
                  if (v + customWater > 1.0) setCustomWater(Math.max(0, Number((1 - v).toFixed(2))));
                }}
              />
            </div>
            <div className="field-group">
              <label>
                <span>
                  Water Fraction (Silicate: {(Math.max(0, 1 - customIron - customWater) * 100).toFixed(0)}%)
                </span>
                <span className="mono">{(customWater * 100).toFixed(0)}%</span>
              </label>
              <input
                type="range"
                min={0.0}
                max={0.5}
                step={0.05}
                value={customWater}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setCustomWater(v);
                  if (customIron + v > 1.0) setCustomIron(Math.max(0, Number((1 - v).toFixed(2))));
                }}
              />
            </div>
            <div className="field-group">
              <label>
                <span>Optional Rotation (ω / ω_crit)</span>
                <span className="mono">{customSpin.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min={0.0}
                max={0.8}
                step={0.05}
                value={customSpin}
                onChange={(e) => setCustomSpin(parseFloat(e.target.value))}
              />
            </div>
            <button className="btn btn-primary-lg" style={{ width: "100%" }} onClick={handleBuildCustom}>
              Apply Custom Planet
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
