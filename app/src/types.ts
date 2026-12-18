// Data types shared by the UI and the FastAPI backend (match the problem's JSON format).

export interface PolygonPiece { id: string; quantity: number; vertices: [number, number][] }
export interface CirclePiece { id: string; quantity: number; radius: number }
export type Piece = PolygonPiece | CirclePiece;

export interface Instance { L: number; W: number; pieces: Piece[] }

export interface InstanceInfo {
  L: number; W: number; types: number; pieces_per_set: number; set_area: number; n_max: number;
}

export interface Placement {
  set_id: number; piece_id: string;
  vertices?: [number, number][]; center?: [number, number];
}
export interface Output { placements: Placement[] }

export interface CheckResult {
  n: number; n_max: number; utilization: number; WA: number; valid: boolean; errors: string[];
}

export type SolveEvent =
  | { type: "log"; msg: string }
  | { type: "status"; t: number; A?: LaneStatus; B?: LaneStatus }
  | { type: "method"; A: number; B: number }
  | { type: "progress"; n: number; output: Output; t: number; src: "A" | "B" }
  | { type: "done"; output: Output; result: CheckResult; time: number; why: string; hybrid?: { chosen: "A" | "B" } }
  | { type: "error"; msg: string };

export interface LaneStatus { alive: boolean; last: number | null; n: number }
