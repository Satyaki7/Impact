import { useEffect, useState } from "react";

export default function StatsPanel({
  simulationRef,
}) {
  const [stats, setStats] = useState({
    fps: 0,
    simTime: 0,
    energy: 0,
  });

  useEffect(() => {
    const interval = setInterval(() => {
      if (!simulationRef.current) return;

      setStats({
        ...simulationRef.current.statsRef
          .current,
      });
    }, 200);

    return () => clearInterval(interval);
  }, [simulationRef]);

  return (
    <div className="panel stats">
      <h3>Simulation Stats</h3>

      <p>FPS: {stats.fps}</p>

      <p>
        Simulation Time:{" "}
        {stats.simTime.toFixed(2)}
      </p>

      <p>
        Total Energy:{" "}
        {stats.energy.toFixed(2)}
      </p>
    </div>
  );
}