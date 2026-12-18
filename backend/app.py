"""FastAPI backend for the Fabric Nesting AI app.

Run (from the project root):  python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
The Tauri app (app/) starts this backend automatically. Opening http://127.0.0.1:8765 in a browser also works.

API
  GET  /api/health                  backend liveness check
  GET  /api/tests/{idx}             training instance idx (0..999) + summary
  POST /api/instance/info           summary of an uploaded instance (set area, n_max, ...)
  POST /api/solve                   start solving {instance, time_limit} -> {job_id} (proposalAB: Fourier GPU + vùng cấm CPU song song)
  GET  /api/jobs/{id}/events        SSE stream: log | progress | done | error
  POST /api/jobs/{id}/stop          stop early (keep the best solution so far)
  POST /api/check                   score {instance, output} with the checker
  POST /api/save                    ghi {path, output} ra file JSON
"""
import asyncio, json, math, os, queue, shutil, sys, tempfile, threading, time, uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solver"))
sys.path.insert(0, ROOT)
import nest, checker  # noqa: E402
import hybrid  # noqa: E402  (proposalAB: Fourier GPU + no-fit polygon CPU chạy song song)

DATA = os.path.join(ROOT, "ITHackathon", "train")
UI = os.path.join(ROOT, "app", "dist")    # build of the React UI (npm run web:build)

app = FastAPI(title="Fabric Nesting AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------- helpers
def summarize(inst):
    A = 0.0
    for p in inst["pieces"]:
        t = nest.PieceType(p)
        A += t.area * t.q
    return dict(L=inst["L"], W=inst["W"], types=len(inst["pieces"]),
                pieces_per_set=sum(p["quantity"] for p in inst["pieces"]),
                set_area=A, n_max=int(inst["L"] * inst["W"] // A))


def validate_instance(inst):
    if not isinstance(inst, dict) or not {"L", "W", "pieces"} <= inst.keys():
        raise HTTPException(400, "Input must have L, W, pieces")


# ---------------------------------------------------------------- instances
@app.get("/api/health")
def health():
    return {"ok": True}



@app.get("/api/tests/{idx}")
def get_test(idx: int):
    p = os.path.join(DATA, f"set_{idx:06d}.json")
    if not os.path.exists(p):
        raise HTTPException(404, f"No instance {idx}")
    inst = json.load(open(p, encoding="utf8"))
    return {"instance": inst, "info": summarize(inst)}


@app.post("/api/instance/info")
def instance_info(inst: dict):
    validate_instance(inst)
    return summarize(inst)


# ---------------------------------------------------------------- solve
class SolveReq(BaseModel):
    instance: dict
    time_limit: Optional[float] = 100.0   # None = unlimited (runs until n_max or Stop)


JOBS = {}                       # job_id -> {"q": Queue, "thread": Thread}
SOLVE_LOCK = threading.Lock()   # solver uses global state (DEADLINE, CANCEL): only one solve at a time


AUTOSAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "export", "autosave")


def _autosave(job_id, out):
    """Keep the best solution of every run on disk (export/autosave/<job>.json), written atomically."""
    try:
        os.makedirs(AUTOSAVE_DIR, exist_ok=True)
        p = os.path.join(AUTOSAVE_DIR, f"{job_id}.json")
        with open(p + ".tmp", "w", encoding="utf8") as f:
            json.dump(out, f)
        os.replace(p + ".tmp", p)
    except Exception:
        pass


def _solve_thread(job_id, req):
    q = JOBS[job_id]["q"]
    cancel = JOBS[job_id]["cancel"]
    t0 = time.time()
    tmpdir = tempfile.mkdtemp(prefix="nest_job_")
    inp_path, out_path = os.path.join(tmpdir, "in.json"), os.path.join(tmpdir, "out.json")
    best = {"n": 0}
    n_by = {"A": 0, "B": 0}
    with SOLVE_LOCK:
        try:
            json.dump(req.instance, open(inp_path, "w", encoding="utf8"))

            def on_progress(src, path, t):
                try:
                    out = json.load(open(path, encoding="utf8"))
                    r = checker.check(req.instance, out)
                except Exception:
                    return                                   # file đang ghi dở hoặc chưa hợp lệ: bỏ qua
                n = r["n"] if r["valid"] else 0
                if n > n_by[src]:
                    n_by[src] = n
                    q.put({"type": "log", "msg": f"[{time.time()-t0:5.1f}s] [{src}] >>> {src} tìm được {n} bộ hợp lệ"})
                    q.put({"type": "progress", "n": n, "output": out, "t": time.time() - t0, "src": src})
                    if n > best["n"]:
                        best["n"] = n
                        _autosave(job_id, out)
                q.put({"type": "method", "A": n_by["A"], "B": n_by["B"]})
                return n

            log = lambda m: q.put({"type": "log", "msg": f"[{time.time()-t0:5.1f}s] {m}"})
            tl = req.time_limit if math.isfinite(req.time_limit) else 3600.0
            info = hybrid.run(inp_path, out_path, tl, workers=4, seed=1, use_a=True, raw_ids=True,
                              on_progress=on_progress, log=log, cancel=cancel,
                              on_status=lambda st: q.put({"type": "status", **st}))
            out = json.load(open(out_path, encoding="utf8")) if os.path.exists(out_path) else {"placements": []}
            res = checker.check(req.instance, out)
            why = (f"{'Fourier (GPU)' if info['chosen']=='A' else 'Vùng cấm (CPU)'} thắng: "
                   f"A={info['n_A']} bộ, B={info['n_B']} bộ · {info['reason']}")
            q.put({"type": "done", "output": out, "result": res, "time": time.time() - t0, "why": why, "hybrid": info})
        except Exception as e:  # noqa
            q.put({"type": "error", "msg": repr(e)})
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


@app.post("/api/solve")
def solve(req: SolveReq):
    validate_instance(req.instance)
    if SOLVE_LOCK.locked():
        raise HTTPException(409, "A solve is already running; stop it or wait for it to finish")
    if req.time_limit is None or req.time_limit <= 0:
        req.time_limit = float("inf")
    else:
        req.time_limit = max(5.0, min(120.0, req.time_limit))
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"q": queue.Queue(), "cancel": threading.Event()}
    th = threading.Thread(target=_solve_thread, args=(job_id, req), daemon=True)
    JOBS[job_id]["thread"] = th
    th.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}/events")
async def events(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")

    async def gen():
        q = job["q"]
        while True:
            try:
                ev = q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.1)
                yield ": ping\n\n"
                continue
            yield f"data: {json.dumps(ev)}\n\n"
            if ev["type"] in ("done", "error"):
                JOBS.pop(job_id, None)
                break
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/jobs/{job_id}/stop")
def stop(job_id: str):
    job = JOBS.get(job_id)
    if job:
        job["cancel"].set()
    return {"ok": True}


# ---------------------------------------------------------------- check / save
class CheckReq(BaseModel):
    instance: dict
    output: dict


@app.post("/api/check")
def check(req: CheckReq):
    validate_instance(req.instance)
    try:
        return checker.check(req.instance, req.output)
    except Exception as e:  # noqa
        raise HTTPException(400, f"Invalid output: {e!r}")


class SaveReq(BaseModel):
    path: str
    output: dict


@app.post("/api/save")
def save(req: SaveReq):
    with open(req.path, "w", encoding="utf8") as f:
        json.dump(req.output, f)
    return {"ok": True, "path": req.path}


# ---------------------------------------------------------------- static UI (usable from a browser)
if os.path.isdir(UI):
    @app.get("/")
    def index():
        return FileResponse(os.path.join(UI, "index.html"))
    app.mount("/", StaticFiles(directory=UI), name="ui")
