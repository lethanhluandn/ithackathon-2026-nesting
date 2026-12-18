// Convert output into prebuilt Path2D shapes for fast drawing and hit-testing.
import type { Instance, Output } from "./types";

export interface Shape {
  set: number;
  typeIndex: number;
  pieceId: string;
  path: Path2D;
  bbox: [number, number, number, number]; // x0, y0, x1, y1 (mm)
}

export function buildShapes(inst: Instance, out: Output): Shape[] {
  const ids = inst.pieces.map((p) => p.id);
  const radius = new Map<string, number>();
  for (const p of inst.pieces) if ("radius" in p) radius.set(p.id, p.radius);

  return out.placements.map((pl) => {
    const typeIndex = Math.max(0, ids.indexOf(pl.piece_id));
    const path = new Path2D();
    let bbox: Shape["bbox"];
    if (pl.vertices) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      pl.vertices.forEach(([x, y], k) => {
        if (k) path.lineTo(x, y); else path.moveTo(x, y);
        x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
      });
      path.closePath();
      bbox = [x0, y0, x1, y1];
    } else {
      const [cx, cy] = pl.center ?? [0, 0];
      const r = radius.get(pl.piece_id) ?? 1;
      path.arc(cx, cy, r, 0, 2 * Math.PI);
      bbox = [cx - r, cy - r, cx + r, cy + r];
    }
    return { set: pl.set_id, typeIndex, pieceId: pl.piece_id, path, bbox };
  });
}

export const typeColor = (i: number, a: number) => `hsla(${(i * 47 + 8) % 360}, 62%, 56%, ${a})`;
export const setColor = (s: number, a: number) => `hsla(${(s * 137.508) % 360}, 58%, 55%, ${a})`;
