import { useEffect, useRef } from "react";

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function drawPlanet(ctx, x, y, radius, color, label, mass) {
  const gradient = ctx.createRadialGradient(
    x - radius * 0.35,
    y - radius * 0.4,
    radius * 0.08,
    x,
    y,
    radius
  );
  gradient.addColorStop(0, "#ffffff");
  gradient.addColorStop(0.12, color);
  gradient.addColorStop(1, "#101827");

  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = gradient;
  ctx.shadowBlur = 18;
  ctx.shadowColor = color;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.textAlign = "center";
  ctx.font = "11px Inter Variable, Inter, sans-serif";
  ctx.fillStyle = "#e7edf5";
  ctx.fillText(label, x, y + radius + 16);
  ctx.fillStyle = "#91a0b5";
  ctx.font = "10px Inter Variable, Inter, sans-serif";
  ctx.fillText(`${mass.toPrecision(3)} M⊕`, x, y + radius + 29);
}

export default function CollisionVisualization({ scenario, replayKey }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const startTime = performance.now();
    const duration = 6000;
    let frameId;

    const draw = (now) => {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      const pixelRatio = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * pixelRatio);
      const pixelHeight = Math.round(height * pixelRatio);

      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }

      ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#080d16";
      ctx.fillRect(0, 0, width, height);

      const elapsed = Math.min(now - startTime, duration);
      const seconds = elapsed / 1000;
      const progress = clamp(seconds / 2.8, 0, 1);
      const target = scenario.target;
      const projectile = scenario.projectile;
      const targetRadius = clamp(
        (target.radiusKm / 6371) * 14,
        9,
        36
      );
      const projectileRadius = clamp(
        (projectile.radiusKm / 6371) * 14,
        8,
        34
      );
      const centerX = width * 0.64;
      const centerY = height * 0.43;
      const contactDistance = targetRadius + projectileRadius;
      const angleRadians =
        (scenario.impactAngleDegrees * Math.PI) / 180;
      const impactOffset = Math.sin(angleRadians) * contactDistance;
      const horizontalContact =
        Math.cos(angleRadians) * contactDistance;
      const approachDistance = Math.max(100, width * 0.37);
      const impactorX =
        centerX -
        horizontalContact -
        approachDistance * (1 - progress);
      const impactorY = centerY - impactOffset;

      ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(24, centerY);
      ctx.lineTo(width - 24, centerY);
      ctx.stroke();
      ctx.setLineDash([]);

      if (seconds < 2.8) {
        drawPlanet(
          ctx,
          centerX,
          centerY,
          targetRadius,
          "#f6bd60",
          target.name,
          target.massEarths
        );
        drawPlanet(
          ctx,
          impactorX,
          impactorY,
          projectileRadius,
          "#70c1e8",
          projectile.name,
          projectile.massEarths
        );
        ctx.textAlign = "left";
        ctx.fillStyle = "#a9b5c6";
        ctx.font = "11px Inter Variable, Inter, sans-serif";
        ctx.fillText(
          `Approach · ${scenario.impactSpeedKmS.toFixed(1)} km/s`,
          18,
          24
        );
      } else if (scenario.requestedOutcome === "merger") {
        const product = scenario.products[0];
        const mergeProgress = clamp((seconds - 2.8) / 0.7, 0, 1);
        const radius =
          targetRadius +
          projectileRadius * mergeProgress * 0.65;

        drawPlanet(
          ctx,
          centerX - horizontalContact * 0.35,
          centerY - impactOffset * 0.25,
          radius,
          "#f2a65a",
          product.name,
          product.massEarths
        );
        ctx.textAlign = "left";
        ctx.fillStyle = "#c8f59f";
        ctx.font = "11px Inter Variable, Inter, sans-serif";
        ctx.fillText("Accretion · single remnant", 18, 24);
      } else if (scenario.requestedOutcome === "hit-and-run") {
        const separation = clamp((seconds - 2.8) / 3.2, 0, 1);
        const targetProduct = scenario.products[0];
        const projectileProduct = scenario.products[1];
        const spread = separation * Math.max(36, width * 0.16);

        drawPlanet(
          ctx,
          centerX + spread,
          centerY + separation * 24,
          clamp((targetProduct.radiusKm / 6371) * 14, 8, 36),
          "#f6bd60",
          targetProduct.name,
          targetProduct.massEarths
        );
        drawPlanet(
          ctx,
          centerX -
            horizontalContact -
            spread * 0.8,
          centerY -
            impactOffset -
            separation * 30,
          clamp((projectileProduct.radiusKm / 6371) * 14, 7, 34),
          "#70c1e8",
          projectileProduct.name,
          projectileProduct.massEarths
        );
        drawDebris(
          ctx,
          centerX - horizontalContact * 0.35,
          centerY - impactOffset * 0.2,
          separation,
          scenario.ejectedMassEarths
        );
        ctx.textAlign = "left";
        ctx.fillStyle = "#c8f59f";
        ctx.font = "11px Inter Variable, Inter, sans-serif";
        ctx.fillText("Hit-and-run · two remnants", 18, 24);
      } else {
        const product = scenario.products[0];
        const spread = clamp((seconds - 2.8) / 3.2, 0, 1);

        drawPlanet(
          ctx,
          centerX - horizontalContact * 0.25,
          centerY - impactOffset * 0.2,
          clamp((product.radiusKm / 6371) * 14, 8, 36),
          "#f2a65a",
          product.name,
          product.massEarths
        );
        drawDebris(
          ctx,
          centerX - horizontalContact * 0.25,
          centerY - impactOffset * 0.2,
          spread,
          scenario.ejectedMassEarths
        );
        ctx.textAlign = "left";
        ctx.fillStyle = "#c8f59f";
        ctx.font = "11px Inter Variable, Inter, sans-serif";
        ctx.fillText(
          `${scenario.title} · ${scenario.fragmentCount} fragments`,
          18,
          24
        );
      }

      if (elapsed < duration) {
        frameId = requestAnimationFrame(draw);
      }
    };

    frameId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frameId);
  }, [scenario, replayKey]);

  return (
    <canvas
      ref={canvasRef}
      className="collision-visualization"
      aria-label={`Animation of ${scenario.title.toLowerCase()}`}
      role="img"
    />
  );
}

function drawDebris(ctx, centerX, centerY, progress, massEarths) {
  if (!massEarths) return;

  const count = 10;
  const spread = 12 + progress * 76;
  ctx.fillStyle = "#d9e3f0";

  for (let index = 0; index < count; index++) {
    const angle = (index / count) * Math.PI * 2;
    const distance = spread * (0.45 + (index % 4) * 0.15);
    ctx.beginPath();
    ctx.arc(
      centerX + Math.cos(angle) * distance,
      centerY + Math.sin(angle) * distance,
      1.5 + (index % 3) * 0.5,
      0,
      Math.PI * 2
    );
    ctx.fill();
  }
}
