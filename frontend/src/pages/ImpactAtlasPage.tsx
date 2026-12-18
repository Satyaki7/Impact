/**
 * @file pages/ImpactAtlasPage.tsx
 * @description Impact Atlas showcase displaying the Sandbox-ready planetary collision
 * case studies with Target vs. Impactor matchups, concise collision stories, and
 * one-click Explore in Sandbox launching.
 */

import { useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  AtlasCaseSummary,
  AtlasLaunchConfigResponse,
} from "../types/impacttrace";

interface ImpactAtlasPageProps {
  onLaunchInSandbox: (launch: AtlasLaunchConfigResponse) => void;
}

export function ImpactAtlasPage({ onLaunchInSandbox }: ImpactAtlasPageProps) {
  const [cases, setCases] = useState<AtlasCaseSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [launchingId, setLaunchingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .listAtlasCases({ launchable_only: true })
      .then((res) => {
        if (!active) return;
        // Put Earth-Moon & Mercury first for immediate familiarity
        const priority = ["CASE-07", "CASE-12", "CASE-03", "CASE-21", "CASE-23", "CASE-20"];
        const sorted = [...res.cases].sort((a, b) => {
          const ia = priority.indexOf(a.case_id);
          const ib = priority.indexOf(b.case_id);
          return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
        });
        setCases(sorted);
      })
      .catch((e) => {
        if (active) setError((e as Error).message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleExplore = async (caseId: string) => {
    setLaunchingId(caseId);
    setError(null);
    try {
      const cfg = await api.getAtlasLaunchConfig(caseId);
      onLaunchInSandbox(cfg);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLaunchingId(null);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "0.75rem",
          padding: "0.2rem 0.25rem",
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem", fontWeight: 700, color: "#f8fafc", letterSpacing: "-0.01em" }}>
            Impact Atlas
          </h2>
          <p style={{ margin: "0.3rem 0 0", fontSize: "0.88rem", color: "#94a3b8" }}>
            Famous planetary collisions you can recreate and simulate directly in your sandbox.
          </p>
        </div>
        <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
          {cases.length} interactive case studies
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      {loading ? (
        <div className="panel" style={{ padding: "2rem", textAlign: "center", color: "#94a3b8" }}>
          Loading Impact Atlas case studies...
        </div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(370px, 1fr))",
            gap: "1.1rem",
          }}
        >
          {cases.map((c) => {
            const isLaunching = launchingId === c.case_id;
            return (
              <article
                key={c.case_id}
                className="panel"
                style={{
                  padding: "1.25rem 1.35rem",
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "space-between",
                  gap: "0.95rem",
                  background: "linear-gradient(180deg, rgba(15,23,42,0.92) 0%, rgba(11,18,34,0.96) 100%)",
                  border: "1px solid rgba(148,163,184,0.16)",
                }}
              >
                <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                  {/* Era & System */}
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      fontSize: "0.74rem",
                      color: "#38bdf8",
                      fontWeight: 600,
                      letterSpacing: "0.02em",
                    }}
                  >
                    <span>{c.era_label || c.domain_category}</span>
                    <span style={{ color: "#64748b", fontWeight: 500 }}>{c.planetary_system}</span>
                  </div>

                  {/* Title */}
                  <h3 style={{ margin: 0, fontSize: "1.08rem", fontWeight: 700, color: "#f8fafc", lineHeight: 1.3 }}>
                    {c.short_title}
                  </h3>

                  {/* Collision Matchup Strip */}
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr auto 1fr",
                      alignItems: "center",
                      gap: "0.55rem",
                      padding: "0.65rem 0.75rem",
                      borderRadius: "8px",
                      background: "rgba(30,41,59,0.55)",
                      border: "1px solid rgba(148,163,184,0.12)",
                    }}
                  >
                    <div>
                      <div style={{ fontSize: "0.66rem", textTransform: "uppercase", color: "#64748b", letterSpacing: "0.05em" }}>
                        Target
                      </div>
                      <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#e2e8f0" }}>
                        {c.target_name || c.body}
                      </div>
                      {c.target_mass_earth != null && (
                        <div className="mono" style={{ fontSize: "0.72rem", color: "#94a3b8" }}>
                          {c.target_mass_earth} M⊕
                        </div>
                      )}
                    </div>

                    <div style={{ textAlign: "center", padding: "0 0.25rem" }}>
                      <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#f59e0b" }}>VS</div>
                      {c.speed_v_esc != null && c.impact_angle_deg != null && (
                        <div className="mono" style={{ fontSize: "0.68rem", color: "#94a3b8", whiteSpace: "nowrap" }}>
                          {c.speed_v_esc} v_esc · {c.impact_angle_deg}°
                        </div>
                      )}
                    </div>

                    <div style={{ textAlign: "right" }}>
                      <div style={{ fontSize: "0.66rem", textTransform: "uppercase", color: "#64748b", letterSpacing: "0.05em" }}>
                        Impactor
                      </div>
                      <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#e2e8f0" }}>
                        {c.impactor_name || "Impactor"}
                      </div>
                      {c.impactor_mass_earth != null && (
                        <div className="mono" style={{ fontSize: "0.72rem", color: "#94a3b8" }}>
                          {c.impactor_mass_earth} M⊕
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Concise 5-6 line Story */}
                  <p style={{ margin: 0, fontSize: "0.85rem", color: "#cbd5e1", lineHeight: 1.6 }}>
                    {c.concise_story || c.short_summary}
                  </p>

                  {/* What we see today */}
                  {c.what_we_see_today && (
                    <div
                      style={{
                        fontSize: "0.78rem",
                        color: "#94a3b8",
                        paddingLeft: "0.65rem",
                        borderLeft: "2px solid rgba(56,189,248,0.5)",
                      }}
                    >
                      <strong style={{ color: "#e2e8f0" }}>Today:</strong> {c.what_we_see_today}
                    </div>
                  )}
                </div>

                {/* Action */}
                <button
                  className="btn btn-primary"
                  style={{ width: "100%", padding: "0.65rem 1rem", fontWeight: 600 }}
                  disabled={isLaunching}
                  onClick={() => handleExplore(c.case_id)}
                >
                  {isLaunching ? "Opening Sandbox..." : "Explore in Sandbox"}
                </button>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
