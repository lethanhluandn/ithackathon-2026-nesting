// Layout view: 2D canvas, drag to pan, scroll to zoom, hover to inspect a piece, click to select its whole set.
import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { Instance } from "../types";
import { setColor, typeColor, type Shape } from "../geometry";

export interface LayoutCanvasHandle { fit: () => void }

interface Props {
  inst: Instance | null;
  shapes: Shape[];
  showSets: number;
  selectedSet: number;
  colorBySet: boolean;
  grid: boolean;
  onPick: (set: number) => void;
}

interface View { s: number; ox: number; oy: number }

const LayoutCanvas = forwardRef<LayoutCanvasHandle, Props>(function LayoutCanvas(
  { inst, shapes, showSets, selectedSet, colorBySet, grid, onPick }, ref,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const view = useRef<View>({ s: 0.2, ox: 20, oy: 20 });
  const hover = useRef(-1);
  const autoFit = useRef(true);   // keep auto-fitting on resize until the user pans/zooms
  const drag = useRef<{ x: number; y: number; ox: number; oy: number; moved: boolean } | null>(null);
  const raf = useRef(0);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const [dragging, setDragging] = useState(false);

  // latest props for the paint function (avoid stale closures)
  const props = useRef({ inst, shapes, showSets, selectedSet, colorBySet, grid });
  props.current = { inst, shapes, showSets, selectedSet, colorBySet, grid };

  const dpr = () => window.devicePixelRatio || 1;

  /** Set the world (mm, y axis up) -> canvas pixel transform. */
  const worldTransform = (ctx: CanvasRenderingContext2D, W: number) => {
    const d = dpr(), v = view.current;
    ctx.setTransform(v.s * d, 0, 0, -v.s * d, v.ox * d, (v.oy + W * v.s) * d);
  };

  /** Fit the fabric centered in the view using the canvas's ACTUAL current size. */
  const fitView = (cv: HTMLCanvasElement, inst: Instance) => {
    const r = cv.getBoundingClientRect(), m = 20;
    const s = Math.max(1e-6, Math.min((r.width - 2 * m) / inst.L, (r.height - 2 * m) / inst.W));
    view.current = { s, ox: (r.width - inst.L * s) / 2, oy: (r.height - inst.W * s) / 2 };
  };

  const paint = useCallback(() => {
    const cv = canvasRef.current; if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const { inst, shapes, showSets, selectedSet, colorBySet, grid } = props.current;
    // pixel buffer always matches the displayed size (avoid drawing at a stale size)
    const rect = cv.getBoundingClientRect();
    const bw = Math.max(1, Math.round(rect.width * dpr())), bh = Math.max(1, Math.round(rect.height * dpr()));
    if (cv.width !== bw || cv.height !== bh) { cv.width = bw; cv.height = bh; }
    if (inst && autoFit.current) fitView(cv, inst);
    const d = dpr(), v = view.current;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#0b101a"; ctx.fillRect(0, 0, cv.width, cv.height);
    if (!inst) return;
    const { L, W } = inst, px = 1 / v.s;
    worldTransform(ctx, W);
    ctx.fillStyle = "#1a2236"; ctx.fillRect(0, 0, L, W);
    if (grid) {
      ctx.strokeStyle = "#2a3550"; ctx.lineWidth = px; ctx.beginPath();
      for (let x = 500; x < L; x += 500) { ctx.moveTo(x, 0); ctx.lineTo(x, W); }
      for (let y = 500; y < W; y += 500) { ctx.moveTo(0, y); ctx.lineTo(L, y); }
      ctx.stroke();
    }
    const dim = selectedSet > 0;
    shapes.forEach((sh, k) => {
      if (sh.set > showSets) return;
      const on = !dim || sh.set === selectedSet;
      const a = on ? 0.85 : 0.18;
      ctx.fillStyle = colorBySet ? setColor(sh.set, a) : typeColor(sh.typeIndex, a);
      ctx.fill(sh.path);
      const hov = k === hover.current;
      ctx.lineWidth = (hov ? 2.2 : on && dim ? 1.4 : 0.6) * px;
      ctx.strokeStyle = hov ? "#ffffff" : on && dim ? "#ffffffcc" : "#0b101a";
      ctx.stroke(sh.path);
    });
    ctx.strokeStyle = "#4f9dff"; ctx.lineWidth = 1.5 * px; ctx.strokeRect(0, 0, L, W);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.fillStyle = "#8b97b3"; ctx.font = "11px Segoe UI";
    ctx.fillText(`${L} × ${W} mm`, v.ox, v.oy - 6);
  }, []);

  const draw = useCallback(() => {
    if (!raf.current) raf.current = requestAnimationFrame(() => { raf.current = 0; paint(); });
  }, [paint]);

  const fit = useCallback(() => {
    autoFit.current = true;   // paint() fits to the actual size
    draw();
  }, [draw]);

  useImperativeHandle(ref, () => ({ fit }), [fit]);

  // canvas size follows its container
  useEffect(() => {
    const cv = canvasRef.current!;
    const ro = new ResizeObserver(() => draw());
    ro.observe(cv);
    window.addEventListener("resize", draw);
    return () => { ro.disconnect(); window.removeEventListener("resize", draw); };
  }, [draw]);

  useEffect(() => { fit(); }, [inst, fit]);
  useEffect(() => { hover.current = -1; draw(); }, [shapes, showSets, selectedSet, colorBySet, grid, draw]);

  const pick = (px: number, py: number): number => {
    const cv = canvasRef.current, { inst, shapes, showSets } = props.current;
    if (!cv || !inst) return -1;
    const v = view.current;
    const x = (px - v.ox) / v.s, y = inst.W - (py - v.oy) / v.s;
    const ctx = cv.getContext("2d")!;
    worldTransform(ctx, inst.W);
    for (let k = shapes.length - 1; k >= 0; k--) {
      const sh = shapes[k], b = sh.bbox;
      if (sh.set > showSets || x < b[0] || x > b[2] || y < b[1] || y > b[3]) continue;
      if (ctx.isPointInPath(sh.path, px * dpr(), py * dpr())) return k;
    }
    return -1;
  };

  // mouse events
  useEffect(() => {
    const cv = canvasRef.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const f = Math.exp(-e.deltaY * 0.0015), v = view.current;
      autoFit.current = false;
      view.current = { s: v.s * f, ox: e.offsetX - (e.offsetX - v.ox) * f, oy: e.offsetY - (e.offsetY - v.oy) * f };
      draw();
    };
    const up = (e: MouseEvent) => {
      const dr = drag.current; if (!dr) return;
      drag.current = null; setDragging(false);
      if (!dr.moved && e.target === cv) {
        const k = pick(e.offsetX, e.offsetY), { shapes, selectedSet } = props.current;
        onPickRef.current(k < 0 ? 0 : shapes[k].set === selectedSet ? 0 : shapes[k].set);
      }
    };
    cv.addEventListener("wheel", wheel, { passive: false });
    window.addEventListener("mouseup", up);
    return () => { cv.removeEventListener("wheel", wheel); window.removeEventListener("mouseup", up); };
  }, [draw]);

  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;

  const onMouseDown = (e: React.MouseEvent) => {
    const v = view.current;
    drag.current = { x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY, ox: v.ox, oy: v.oy, moved: false };
  };

  const onMouseMove = (e: React.MouseEvent) => {
    const { offsetX: x, offsetY: y } = e.nativeEvent, dr = drag.current;
    if (dr) {
      const dx = x - dr.x, dy = y - dr.y;
      if (Math.abs(dx) + Math.abs(dy) > 3 && !dr.moved) {
        dr.moved = true; autoFit.current = false; setDragging(true); setTip(null);
      }
      if (dr.moved) { view.current = { ...view.current, ox: dr.ox + dx, oy: dr.oy + dy }; draw(); }
      return;
    }
    const k = pick(x, y);
    if (k !== hover.current) { hover.current = k; draw(); }
    if (k >= 0) {
      const sh = props.current.shapes[k];
      setTip({ x: x + 14, y: y + 10, text: `${sh.pieceId} · set #${sh.set}` });
    } else setTip(null);
  };

  const onMouseLeave = () => { setTip(null); if (hover.current >= 0) { hover.current = -1; draw(); } };

  return (
    <div className="stage">
      <canvas ref={canvasRef} className={dragging ? "drag" : ""}
        onMouseDown={onMouseDown} onMouseMove={onMouseMove} onMouseLeave={onMouseLeave} />
      {tip && <div className="tip" style={{ left: tip.x, top: tip.y }}>{tip.text}</div>}
    </div>
  );
});

export default LayoutCanvas;
