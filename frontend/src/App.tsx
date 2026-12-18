/**
 * @file App.tsx
 * @description Top-level ImpactTrace application shell and 3-tab navigation router
 * (Planetary Sandbox, Impact Atlas, Simulations). Coordinates launching curated
 * Impact Atlas case studies directly into the Planetary Sandbox.
 */

import { useState } from "react";
import { ImpactAtlasPage } from "./pages/ImpactAtlasPage";
import { SandboxPage } from "./pages/SandboxPage";
import { SimulationsPage } from "./pages/SimulationsPage";
import type { AtlasLaunchConfigResponse } from "./types/impacttrace";

type TabId = "sandbox" | "atlas" | "simulations";

export function App() {
  const [tab, setTab] = useState<TabId>("sandbox");
  const [atlasLaunch, setAtlasLaunch] = useState<AtlasLaunchConfigResponse | null>(null);

  const handleLaunchAtlasCase = (cfg: AtlasLaunchConfigResponse) => {
    setAtlasLaunch(cfg);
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
      </header>

      <main className="main-content">
        {tab === "sandbox" && <SandboxPage initialAtlasLaunch={atlasLaunch} />}
        {tab === "atlas" && <ImpactAtlasPage onLaunchInSandbox={handleLaunchAtlasCase} />}
        {tab === "simulations" && <SimulationsPage />}
      </main>
    </div>
  );
}

export default App;
