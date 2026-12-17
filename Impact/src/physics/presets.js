function body(x, y, vx, vy, mass, radius, color) {
  return {
    id: crypto.randomUUID(),
    x,
    y,
    vx,
    vy,
    mass,
    radius,
    color,
    trail: [],
  };
}

export function createStableOrbitPreset() {
  return [
    body(500, 350, 0, 0, 5000, 20, "#FFD166"),
    body(700, 350, 0, -3.8, 10, 6, "#00D1FF"),
    body(300, 350, 0, 4.2, 12, 7, "#EF476F"),
  ];
}

export function createBinaryPreset() {
  return [
    body(450, 350, 0, -1.5, 2500, 18, "#FF006E"),
    body(650, 350, 0, 1.5, 2500, 18, "#3A86FF"),
    body(850, 350, 0, -4, 20, 6, "#FFFFFF"),
  ];
}