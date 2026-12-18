import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
} from "react";

import {
  velocityVerletStep,
  computeTotalEnergy,
} from "../physics/physics";

const WIDTH = window.innerWidth;
const HEIGHT = window.innerHeight;

const MAX_TRAIL_LENGTH = 600;
const LAUNCH_VELOCITY_SCALE = 0.03;

const SimulationCanvas = forwardRef(
  (
    {
      bodies,
      setBodies,
      paused,
      settings,
    },
    ref
  ) => {
    const canvasRef = useRef();
    const animationRef = useRef();

    const bodiesRef = useRef(bodies);

    // trails stored separately
    const trailsRef = useRef({});

    const statsRef = useRef({
      fps: 0,
      simTime: 0,
      energy: 0,
    });

    const draggingRef = useRef(null);

    useEffect(() => {
      bodiesRef.current = bodies;

      // initialize trails for new bodies
      bodies.forEach((b) => {
        if (!trailsRef.current[b.id]) {
          trailsRef.current[b.id] = [];
        }
      });
    }, [bodies]);

    useImperativeHandle(ref, () => ({
      clearTrails() {
        trailsRef.current = {};
      },

      statsRef,
    }));

    useEffect(() => {
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d");

      let lastTime = performance.now();

      const loop = (now) => {
        const dt =
          ((now - lastTime) / 1000) *
          settings.timeScale;

        lastTime = now;

        statsRef.current.fps = Math.round(
          1 / Math.max(dt, 0.0001)
        );

        // ===== PHYSICS =====
        if (!paused) {
          setBodies((prev) => {
            const drag = draggingRef.current;
            const updated = velocityVerletStep(
              prev,
              dt,
              settings.gravity
            ).map((body) =>
              drag?.id === body.id
                ? {
                    ...body,
                    x: drag.mode === "move" ? drag.current.x : body.x,
                    y: drag.mode === "move" ? drag.current.y : body.y,
                    vx: 0,
                    vy: 0,
                  }
                : body
            );

            updated.forEach((b) => {
              if (!trailsRef.current[b.id]) {
                trailsRef.current[b.id] = [];
              }

            //   trailsRef.current[b.id].push({
            //     x: b.x,
            //     y: b.y,
            //   });
              const trail = trailsRef.current[b.id];

const last =
  trail[trail.length - 1];

if (last) {
  const steps = 3;

  for (let s = 1; s <= steps; s++) {
    trail.push({
      x:
        last.x +
        ((b.x - last.x) * s) / steps,

      y:
        last.y +
        ((b.y - last.y) * s) / steps,
    });
  }
} else {
  trail.push({
    x: b.x,
    y: b.y,
  });
}
              if (
                trailsRef.current[b.id]
                  .length >
                MAX_TRAIL_LENGTH
              ) {
                trailsRef.current[
                  b.id
                ].shift();
              }
            });

            statsRef.current.energy =
              computeTotalEnergy(
                updated,
                settings.gravity
              );

            statsRef.current.simTime += dt;

            bodiesRef.current = updated;

            return updated;
          });
        }

        // ===== RENDER =====

        ctx.clearRect(0, 0, WIDTH, HEIGHT);

        ctx.fillStyle = "#050816";
        ctx.fillRect(0, 0, WIDTH, HEIGHT);

        const renderBodies =
          bodiesRef.current;

        // ===== DRAW TRAILS =====
        if (settings.showTrails) {
          renderBodies.forEach((b) => {
            const trail =
              trailsRef.current[b.id];

            if (
              !trail ||
              trail.length < 2
            )
              return;

            ctx.beginPath();

            for (
              let i = 0;
              i < trail.length;
              i++
            ) {
              const p = trail[i];

              if (i === 0) {
                ctx.moveTo(p.x, p.y);
              } else {
                ctx.lineTo(p.x, p.y);
              }
            }

            ctx.strokeStyle = b.color;
            ctx.lineWidth = 2;

            ctx.globalAlpha = 0.7;

            ctx.stroke();

            ctx.globalAlpha = 1;
          });
        }

        // ===== DRAW BODIES =====
        renderBodies.forEach((b) => {
          ctx.beginPath();

          ctx.arc(
            b.x,
            b.y,
            b.radius,
            0,
            Math.PI * 2
          );

          ctx.fillStyle = b.color;

          ctx.shadowBlur = 20;
          ctx.shadowColor = b.color;

          ctx.fill();

          ctx.shadowBlur = 0;

          const drag = draggingRef.current;
          if (drag?.id === b.id) {
            const deltaX = drag.current.x - drag.origin.x;
            const deltaY = drag.current.y - drag.origin.y;
            const dragLength = Math.hypot(deltaX, deltaY);

            if (dragLength > 4) {
              const directionX = deltaX / dragLength;
              const directionY = deltaY / dragLength;
              const arrowLength = Math.min(120, dragLength * 0.8);
              const endX = b.x + directionX * arrowLength;
              const endY = b.y + directionY * arrowLength;

              ctx.strokeStyle = "#c8f59f";
              ctx.fillStyle = "#c8f59f";
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.moveTo(b.x, b.y);
              ctx.lineTo(endX, endY);
              ctx.stroke();
              ctx.beginPath();
              ctx.moveTo(endX, endY);
              ctx.lineTo(
                endX - directionX * 9 - directionY * 5,
                endY - directionY * 9 + directionX * 5
              );
              ctx.lineTo(
                endX - directionX * 9 + directionY * 5,
                endY - directionY * 9 - directionX * 5
              );
              ctx.closePath();
              ctx.fill();
              ctx.fillStyle = "#e2f5cf";
              ctx.font = "11px Inter Variable, Inter, sans-serif";
              ctx.fillText(
                `Release to launch · ${(dragLength * LAUNCH_VELOCITY_SCALE).toFixed(1)} px/s`,
                endX + 8,
                endY - 8
              );
            }
          }

          if (b.rotationRate) {
            const markerAngle = b.rotationAngle || 0;
            ctx.beginPath();
            ctx.arc(
              b.x + Math.cos(markerAngle) * b.radius * 0.65,
              b.y + Math.sin(markerAngle) * b.radius * 0.65,
              Math.max(1.5, b.radius * 0.12),
              0,
              Math.PI * 2
            );
            ctx.fillStyle = "#ffffff";
            ctx.fill();
          }

          // labels
          ctx.fillStyle = "white";
          ctx.font = "12px Inter Variable, Inter, sans-serif";

          const speed = Math.sqrt(
            b.vx * b.vx + b.vy * b.vy
          ).toFixed(2);

          ctx.fillText(
            b.name || `m:${Math.round(b.mass)}`,
            b.x + 12,
            b.y - 10
          );

          ctx.fillText(
            `v:${speed}`,
            b.x + 12,
            b.y + 5
          );
        });

        animationRef.current =
          requestAnimationFrame(loop);
      };

      animationRef.current =
        requestAnimationFrame(loop);

      return () =>
        cancelAnimationFrame(animationRef.current);
    }, [
      paused,
      settings.gravity,
      settings.timeScale,
      settings.showTrails,
      setBodies,
    ]);

    const getMousePos = (e) => {
      const rect =
        canvasRef.current.getBoundingClientRect();

      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      };
    };

    const handlePointerDown = (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const pos = getMousePos(e);

      for (const body of bodiesRef.current) {
        const dx = pos.x - body.x;
        const dy = pos.y - body.y;

        if (
          Math.sqrt(dx * dx + dy * dy) <
          body.radius
        ) {
          draggingRef.current = {
            id: body.id,
            pointerId: e.pointerId,
            origin: pos,
            current: pos,
            mode: "move",
          };
          canvasRef.current.setPointerCapture(e.pointerId);
          setBodies((previous) =>
            previous.map((item) =>
              item.id === body.id ? { ...item, vx: 0, vy: 0 } : item
            )
          );
          return;
        }
      }

      const newBody = {
        id: crypto.randomUUID(),

        x: pos.x,
        y: pos.y,

        vx: 0,
        vy: 0,

        mass: 100,
        radius: 8,

        color: "#ffffff",

        trail: [],
      };

      trailsRef.current[newBody.id] =
        [];

      draggingRef.current = {
        id: newBody.id,
        pointerId: e.pointerId,
        origin: pos,
        current: pos,
        mode: "launch",
      };
      canvasRef.current.setPointerCapture(e.pointerId);
      setBodies((prev) => [
        ...prev,
        newBody,
      ]);
    };

    const handlePointerMove = (e) => {
      const drag = draggingRef.current;
      if (!drag || drag.pointerId !== e.pointerId) return;

      const pos = getMousePos(e);
      draggingRef.current = { ...drag, current: pos };

      if (drag.mode === "move") {
        setBodies((prev) =>
          prev.map((b) =>
            b.id === drag.id
            ? {
                ...b,
                x: pos.x,
                y: pos.y,
                vx: 0,
                vy: 0,
              }
            : b
          )
        );
      }
    };

    const handlePointerUp = (e) => {
      const drag = draggingRef.current;
      if (!drag || drag.pointerId !== e.pointerId) return;

      const end = getMousePos(e);
      const vx = (end.x - drag.origin.x) * LAUNCH_VELOCITY_SCALE;
      const vy = (end.y - drag.origin.y) * LAUNCH_VELOCITY_SCALE;
      draggingRef.current = null;

      setBodies((prev) =>
        prev.map((b) =>
          b.id === drag.id
            ? {
                ...b,
                x: drag.mode === "move" ? end.x : b.x,
                y: drag.mode === "move" ? end.y : b.y,
                vx: end.x === drag.origin.x && end.y === drag.origin.y ? 0 : vx,
                vy: end.x === drag.origin.x && end.y === drag.origin.y ? 0 : vy,
              }
            : b
        )
      );
    };

    const handlePointerCancel = (e) => {
      const drag = draggingRef.current;
      if (!drag || drag.pointerId !== e.pointerId) return;
      draggingRef.current = null;
      setBodies((prev) =>
        prev.map((b) =>
          b.id === drag.id ? { ...b, vx: 0, vy: 0 } : b
        )
      );
    };

    return (
      <canvas
        ref={canvasRef}
        width={WIDTH}
        height={HEIGHT}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel}
      />
    );
  }
);

export default SimulationCanvas;