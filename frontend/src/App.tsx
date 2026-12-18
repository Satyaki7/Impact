/**
 * @file App.tsx
 * @description Top-level ImpactTrace application shell and 3-tab navigation router
 * (Planetary Sandbox, Impact Atlas, Simulations). Displays live startup CPU/CUDA
 * hardware status and coordinates launching Impact Atlas cases or replaying saved
 * simulations inside the Planetary Sandbox.
 */

import { useEffect, useState } from "react";
import { api } from "./api/client";
import { ImpactAtlasPage } from "./pages/ImpactAtlasPage";
import { SandboxPage } from "./pages/SandboxPage";
import { SimulationsPage } from "./pages/SimulationsPage";
import type { AtlasLaunchConfigResponse, HardwareCapabilities } from "./types/impacttrace";

type TabId = "sandbox" | "atlas" | "simulations";

export function App() {
  const [tab, setTab] = useState<TabId>("sandbox");
  const [atlasLaunch, setAtlasLaunch] = useState<AtlasLaunchConfigResponse | null>(null);
  const [resumeJobId, setResumeJobId] = useState<string | null>(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("job");
  });
  const [hardware, setHardware] = useState<HardwareCapabilities | null>(null);

  useEffect(() => {
    api.getSystemHardware().then(setHardware).catch(() => {});
  }, []);

  const handleLaunchAtlasCase = (cfg: AtlasLaunchConfigResponse) => {
    setResumeJobId(null);
    setAtlasLaunch(cfg);
    setTab("sandbox");
  };

  const handleOpenJobInSandbox = (jobId: string) => {
    setResumeJobId(jobId);
    const url = new URL(window.location.href);
    url.searchParams.set("job", jobId);
    window.history.replaceState({}, "", url.toString());
    setTab("sandbox");
  };

  return (
    <div className="app-shell">
      <header className="navbar">
        <div className="brand">
          <span>IMPACTTRACE</span>
        </div>
        <nav className="nav-tabs" aria-label="Primary navigation">
          <button
            className={`nav-tab ${tab === "sandbox" ? "active" : ""}`}
            onClick={() => setTab("sandbox")}
          >
            Planetary Sandbox
          </button>
          <button
            className={`nav-tab ${tab === "atlas" ? "active" : ""}`}
            onClick={() => setTab("atlas")}
          >
            Impact Atlas
          </button>
          <button
            className={`nav-tab ${tab === "simulations" ? "active" : ""}`}
            onClick={() => setTab("simulations")}
          >
            Simulations
          </button>
        </nav>

        {hardware && (
          <div className="obs-hw-pill" title={hardware.startup_summary}>
            <span className={`obs-hw-dot ${hardware.compute_backend === "cuda" ? "cuda" : ""}`} />
            {hardware.compute_backend === "cuda"
              ? `CUDA · ${hardware.gpu_name?.replace("NVIDIA GeForce ", "") || "GPU"}`
              : `CPU · ${hardware.configured_cpu_threads}T`}
          </div>
        )}
      </header>

      <main className="main-content">
        {tab === "sandbox" && (
          <SandboxPage initialAtlasLaunch={atlasLaunch} initialJobId={resumeJobId} />
        )}
        {tab === "atlas" && <ImpactAtlasPage onLaunchInSandbox={handleLaunchAtlasCase} />}
        {tab === "simulations" && <SimulationsPage onOpenInSandbox={handleOpenJobInSandbox} />}
      </main>
    </div>
  );
}

export default App;
