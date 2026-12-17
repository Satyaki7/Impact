const G = 1;
const SOFTENING = 25;

export function computeAccelerations(bodies, gravityScale) {
  const acc = bodies.map(() => ({ ax: 0, ay: 0 }));

  for (let i = 0; i < bodies.length; i++) {
    for (let j = i + 1; j < bodies.length; j++) {
      const a = bodies[i];
      const b = bodies[j];

      const dx = b.x - a.x;
      const dy = b.y - a.y;

      const distSq = dx * dx + dy * dy + SOFTENING;
      const dist = Math.sqrt(distSq);

      const interactionScale = (G * gravityScale) / (distSq * dist);

      acc[i].ax += interactionScale * b.mass * dx;
      acc[i].ay += interactionScale * b.mass * dy;

      acc[j].ax -= interactionScale * a.mass * dx;
      acc[j].ay -= interactionScale * a.mass * dy;
    }
  }

  return acc;
}

export function velocityVerletStep(
  bodies,
  dt,
  gravityScale
) {
  const acc1 = computeAccelerations(
    bodies,
    gravityScale
  );

  const updated = bodies.map((b, i) => ({
    ...b,

    x:
      b.x +
      b.vx * dt +
      0.5 * acc1[i].ax * dt * dt,

    y:
      b.y +
      b.vy * dt +
      0.5 * acc1[i].ay * dt * dt,
    rotationAngle: Number.isFinite(b.rotationRate)
      ? (b.rotationAngle || 0) + b.rotationRate * dt
      : b.rotationAngle,
  }));

  const acc2 = computeAccelerations(
    updated,
    gravityScale
  );

  for (let i = 0; i < updated.length; i++) {
    updated[i].vx +=
      0.5 *
      (acc1[i].ax + acc2[i].ax) *
      dt;

    updated[i].vy +=
      0.5 *
      (acc1[i].ay + acc2[i].ay) *
      dt;
  }

  return mergeCollisions(updated);
}

function mergeCollisions(bodies) {
  const merged = [];
  const used = new Set();

  for (let i = 0; i < bodies.length; i++) {
    if (used.has(i)) continue;

    let bodyA = bodies[i];

    for (let j = i + 1; j < bodies.length; j++) {
      if (used.has(j)) continue;

      const bodyB = bodies[j];

      const dx = bodyB.x - bodyA.x;
      const dy = bodyB.y - bodyA.y;

      const dist = Math.sqrt(dx * dx + dy * dy);

      if (dist < bodyA.radius + bodyB.radius) {
        const totalMass = bodyA.mass + bodyB.mass;

        bodyA = {
          ...bodyA,
          mass: totalMass,

          x:
            (bodyA.x * bodyA.mass +
              bodyB.x * bodyB.mass) /
            totalMass,

          y:
            (bodyA.y * bodyA.mass +
              bodyB.y * bodyB.mass) /
            totalMass,

          vx:
            (bodyA.vx * bodyA.mass +
              bodyB.vx * bodyB.mass) /
            totalMass,

          vy:
            (bodyA.vy * bodyA.mass +
              bodyB.vy * bodyB.mass) /
            totalMass,

          radius: Math.sqrt(
            bodyA.radius * bodyA.radius +
              bodyB.radius * bodyB.radius
          ),
        };

        used.add(j);
      }
    }

    merged.push(bodyA);
  }

  return merged;
}

export function computeTotalEnergy(bodies, gravityScale) {
  let kinetic = 0;
  let potential = 0;

  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];

    kinetic +=
      0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy);

    for (let j = i + 1; j < bodies.length; j++) {
      const other = bodies[j];

      const dx = other.x - b.x;
      const dy = other.y - b.y;

      const dist = Math.sqrt(
        dx * dx + dy * dy + SOFTENING
      );

      potential -=
        (G *
          gravityScale *
          b.mass *
          other.mass) /
        dist;
    }
  }

  return kinetic + potential;
}