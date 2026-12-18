// UI panels: stats bar, Input, Solve, Output.
import { useEffect, useRef } from "react";
import type { CheckResult, InstanceInfo } from "../types";

const fmt = (x: number) => Math.round(x).toLocaleString("vi-VN");

// ------------------------------------------------------------------ stats
export interface Stats {
  nText: string; result: CheckResult | null; time: number | null; methods: { A: number; B: number } | null;
}

export function StatsBar({ nText, result, time, methods }: Stats) {
  const valid = result ? (result.valid ? "ok" : "bad") : "";
  return (
    <header className="stats">
      <div className="brand">Fabric Nesting <span>AI</span></div>
      <Card k="Sets n" v={nText} />
      <Card k="Fabric utilization" v={result ? `${(result.utilization * 100).toFixed(2)}%` : "–"} />
      <Card k="Waste area WA (mm²)" v={result ? fmt(result.WA) : "–"} />
      <Card k="Checker" v={result ? (result.valid ? "Valid ✓" : "Invalid ✗") : "–"} cls={valid} />
      <Card k="Fourier GPU (A) | No-fit CPU (B)" v={methods ? `${methods.A} | ${methods.B}` : "–"} />
      <Card k="Time" v={time !== null ? `${time.toFixed(1)} s` : "–"} />
    </header>
  );
}

function Card({ k, v, cls = "" }: { k: string; v: string; cls?: string }) {
  return <div className="card"><div className="k">{k}</div><div className={`v ${cls}`}>{v}</div></div>;
}

// ------------------------------------------------------------------ input
interface InputProps {
  idx: number; setIdx: (i: number) => void; info: InstanceInfo | null;
  onLoad: (i: number) => void; onOpen: () => void;
}

export function InputPanel({ idx, setIdx, info, onLoad, onOpen }: InputProps) {
  return (
    <section>
      <h2>1 · Input</h2>
      <label className="row">Training instance
        <input type="number" min={0} max={999} value={idx}
          onChange={(e) => setIdx(+e.target.value)} onKeyDown={(e) => e.key === "Enter" && onLoad(idx)} />
        <button onClick={() => onLoad(idx)}>Load</button>
        <button title="Random instance" onClick={() => onLoad(Math.floor(Math.random() * 1000))}>🎲</button>
      </label>
      <button className="wide" onClick={onOpen}>Open input JSON… <kbd>Ctrl+O</kbd></button>
      <p className="muted">
        {info ? `Fabric ${info.L}×${info.W} mm · ${info.types} types · ${info.pieces_per_set} pieces/set\n` +
          `Area per set: ${fmt(info.set_area)} mm² · area-bound max n: ${info.n_max}` : "–"}
      </p>
    </section>
  );
}

// ------------------------------------------------------------------ solve
interface SolveProps {
  timeLimit: number; setTimeLimit: (t: number) => void;
  running: boolean; done: boolean; log: string[]; onSolve: () => void; onStop: () => void;
}

const TL_MAX = 120;   // last finite notch; one step past it = unlimited (Infinity)

export function SolvePanel(p: SolveProps) {
  const logRef = useRef<HTMLPreElement>(null);
  useEffect(() => { const el = logRef.current; if (el) el.scrollTop = el.scrollHeight; }, [p.log]);
  return (
    <section className="grow">
      <h2>2 · Solve</h2>
      <label className="col">Time limit: <b>{Number.isFinite(p.timeLimit) ? `${p.timeLimit} s` : "∞ (không giới hạn)"}</b>
        <input type="range" min={10} max={TL_MAX + 1}
          value={Number.isFinite(p.timeLimit) ? p.timeLimit : TL_MAX + 1}
          onChange={(e) => { const v = +e.target.value; p.setTimeLimit(v > TL_MAX ? Infinity : v); }} />
      </label>
      {!Number.isFinite(p.timeLimit) && <p style={{ margin: 0, fontSize: "0.85em", opacity: 0.7 }}>Chạy tới khi đạt n_max hoặc bấm Stop.</p>}
      <div className="row">
        <button className="primary" disabled={p.running} onClick={p.onSolve}>▶ Solve <kbd>Ctrl+↵</kbd></button>
        <button disabled={!p.running} onClick={p.onStop}>■ Stop</button>
      </div>
      <div className={`prog ${p.running ? "busy" : ""}`}><div style={{ width: p.done && !p.running ? "100%" : undefined }} /></div>
      <pre ref={logRef} className="log">{p.log.join("\n")}</pre>
    </section>
  );
}

// ------------------------------------------------------------------ output
interface OutputProps {
  maxSet: number; selectedSet: number; onSelect: (s: number) => void;
  errors: string[]; onSave: () => void; onCheck: () => void;
}

export function OutputPanel({ maxSet, selectedSet, onSelect, errors, onSave, onCheck }: OutputProps) {
  const listRef = useRef<HTMLUListElement>(null);
  useEffect(() => {
    listRef.current?.querySelector(".sel")?.scrollIntoView({ block: "nearest" });
  }, [selectedSet]);
  return (
    <section className="grow">
      <h2>3 · Output</h2>
      <p className="muted">Placed sets (click to highlight)</p>
      <ul ref={listRef} className="sets">
        {Array.from({ length: maxSet }, (_, i) => i + 1).map((s) => (
          <li key={s} className={s === selectedSet ? "sel" : ""} onClick={() => onSelect(s === selectedSet ? 0 : s)}>
            Set #{s}
          </li>
        ))}
      </ul>
      <pre className="errs">{errors.join("\n")}</pre>
      <button className="wide" onClick={onSave}>💾 Save output.json… <kbd>Ctrl+S</kbd></button>
      <button className="wide" onClick={onCheck}>Open another output &amp; check…</button>
    </section>
  );
}
