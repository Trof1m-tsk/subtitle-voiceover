// Maps the unit square (u, v in 0..1) onto an arbitrary quad.
// Corners order: top-left, top-right, bottom-right, bottom-left.
// Classic square-to-quad projective mapping (Heckbert, 1989).
export function squareToQuad(corners) {
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = corners;
  const dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
  const dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
  let a, b, c, d, e, f, g, h;
  if (Math.abs(dx3) < 1e-9 && Math.abs(dy3) < 1e-9) {
    g = 0; h = 0;
  } else {
    const det = dx1 * dy2 - dx2 * dy1;
    g = (dx3 * dy2 - dx2 * dy3) / det;
    h = (dx1 * dy3 - dx3 * dy1) / det;
  }
  a = x1 - x0 + g * x1; b = x3 - x0 + h * x3; c = x0;
  d = y1 - y0 + g * y1; e = y3 - y0 + h * y3; f = y0;
  return (u, v) => {
    const w = g * u + h * v + 1;
    return [(a * u + b * v + c) / w, (d * u + e * v + f) / w];
  };
}

// Inverse of squareToQuad: point inside the quad -> (u, v) in the unit square.
export function quadToSquare(corners) {
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = corners;
  const dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
  const dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
  let g = 0, h = 0;
  if (Math.abs(dx3) >= 1e-9 || Math.abs(dy3) >= 1e-9) {
    const det = dx1 * dy2 - dx2 * dy1;
    g = (dx3 * dy2 - dx2 * dy3) / det;
    h = (dx1 * dy3 - dx3 * dy1) / det;
  }
  const a = x1 - x0 + g * x1, b = x3 - x0 + h * x3, c = x0;
  const d = y1 - y0 + g * y1, e = y3 - y0 + h * y3, f = y0;
  // Solve: (a - g x) u + (b - h x) v = x - c ; (d - g y) u + (e - h y) v = y - f
  return (x, y) => {
    const A = a - g * x, B = b - h * x, C = d - g * y, D = e - h * y;
    const det = A * D - B * C;
    if (Math.abs(det) < 1e-12) return [NaN, NaN];
    return [((x - c) * D - B * (y - f)) / det, (A * (y - f) - (x - c) * C) / det];
  };
}

// Renders a rectified region of the TV into `out` (ImageData).
// src: ImageData of a crop of the camera frame, starting at (ox, oy) in frame pixels.
// map: (u, v) -> frame pixel coords. region: {x0, y0, x1, y1} in TV-normalized coords.
export function rectify(src, ox, oy, map, region, out) {
  const W = out.width, H = out.height;
  const sw = src.width, sh = src.height, sd = src.data, od = out.data;
  for (let j = 0; j < H; j++) {
    const v = region.y0 + ((j + 0.5) / H) * (region.y1 - region.y0);
    for (let i = 0; i < W; i++) {
      const u = region.x0 + ((i + 0.5) / W) * (region.x1 - region.x0);
      let [x, y] = map(u, v);
      x -= ox + 0.5; y -= oy + 0.5;
      const xi = Math.floor(x), yi = Math.floor(y);
      const o = (j * W + i) * 4;
      if (xi < 0 || yi < 0 || xi >= sw - 1 || yi >= sh - 1) {
        od[o] = od[o + 1] = od[o + 2] = 0; od[o + 3] = 255;
        continue;
      }
      const fx = x - xi, fy = y - yi;
      const p00 = (yi * sw + xi) * 4, p10 = p00 + 4, p01 = p00 + sw * 4, p11 = p01 + 4;
      for (let k = 0; k < 3; k++) {
        const top = sd[p00 + k] * (1 - fx) + sd[p10 + k] * fx;
        const bot = sd[p01 + k] * (1 - fx) + sd[p11 + k] * fx;
        od[o + k] = top * (1 - fy) + bot * fy;
      }
      od[o + 3] = 255;
    }
  }
}

// Bounding box (in frame pixels) of a TV-normalized region, with padding.
export function regionBounds(map, region, frameW, frameH, pad = 4) {
  const pts = [
    map(region.x0, region.y0), map(region.x1, region.y0),
    map(region.x1, region.y1), map(region.x0, region.y1),
  ];
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x = Math.max(0, Math.floor(Math.min(...xs)) - pad);
  const y = Math.max(0, Math.floor(Math.min(...ys)) - pad);
  const x2 = Math.min(frameW, Math.ceil(Math.max(...xs)) + pad);
  const y2 = Math.min(frameH, Math.ceil(Math.max(...ys)) + pad);
  return { x, y, w: Math.max(1, x2 - x), h: Math.max(1, y2 - y) };
}
