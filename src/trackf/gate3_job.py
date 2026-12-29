"""Gate 3 pilot job: TradeTSFormer variants (VARIANTS="name:k=v,k=v;name2:...") x SEEDS on the validation phase."""
import json, os, subprocess, sys, tarfile, time, datetime, glob
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trackf.data.gate1_job import push_dir, sh, STORE, WORK  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PID = os.environ.get("PILOT_ID", "p1")
BRANCH = f"r/gate3-pilot-{PID}"; STATUS = f"r/status-gate3-pilot-{PID}"
VARIANTS = os.environ.get("VARIANTS", "full:")
SEEDS = os.environ.get("SEEDS", "1,2")
WORKERS = int(os.environ.get("WORKERS", "4"))
OUT = WORK / "gate3"; T0 = time.time()
PHASE = os.environ.get("PHASE", "val")


def status(state, extra=None):
    s = {"job": f"gate3-pilot-{PID}", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3),
         "commit": sh("git rev-parse HEAD", cwd=ROOT).stdout.strip(), "variants": VARIANTS, "seeds": SEEDS}
    s.update(extra or {}); p = WORK / "status3.json"; p.write_text(json.dumps(s, indent=1))
    push_dir([p], STATUS, f"status {state}"); print("STATUS", json.dumps(s), flush=True)


def main():
    status("started")
    d = WORK / "g1"
    sh(f"rm -rf {d} && cp -r {STORE}/r/gate1-pull {d}")
    for t in ("trackf_gate1_comtrade_raw.tar.gz", "trackf_gate1_aux_raw.tar.gz"):
        with tarfile.open(d / t) as tf:
            tf.extractall(WORK, filter="data")
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "trackf.panel", str(WORK / "comtrade_cache"), str(ROOT / "configs/gate2/panel.json"), str(OUT)], env=env, capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-500:], flush=True)
    prior_arg = ""
    if "use_prior=true" in VARIANTS:
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "trackf.models.stat_prior", "--panel", str(OUT / "panel.parquet"), "--out", str(OUT / "prior_val.parquet"),
                            "--last-origin", "2023-11" if PHASE == "val" else "2024-11", "--n-jobs", str(os.cpu_count())], env=env, capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-1500:], flush=True)
        status("prior_done", {"prior_sec": round(time.time() - t)})
        prior_arg = f"--prior {OUT}/prior_val.parquet"  # covers test origins when PHASE=test
    kind = os.environ.get("MODEL_KIND", "tts")
    jobs = []
    for v in filter(None, VARIANTS.split(";")):
        name, sets = v.split(":", 1)
        smap = dict(x.split("=", 1) for x in filter(None, os.environ.get("SEEDS_MAP", "").split(";")))
        for s in smap.get(name, SEEDS).split(","):
            jobs.append((name, sets, s))
    threads = max(1, (os.cpu_count() or 4) // WORKERS)
    per = [jobs[i::WORKERS] for i in range(WORKERS)]
    procs = []
    for i, js in enumerate(per):
        if not js:
            continue
        script = ";".join(
            (f"{sys.executable} -m trackf.models.tts_run --panel {OUT}/panel.parquet --meta {OUT}/panel_meta.csv --aux {WORK}/aux --out {OUT}/w{i} --phase {PHASE} --variant {n} --set '{st}' --seeds {s} {prior_arg} {os.environ.get('EXTRA', '')}"
             if kind == "tts" else
             f"{sys.executable} -m trackf.models.tsfm_run --panel {OUT}/panel.parquet --meta {OUT}/panel_meta.csv --aux {WORK}/aux --out {OUT}/w{i} --phase {PHASE} --variant {n} --seeds {s} {os.environ.get('EXTRA', '')}")
            for n, st, s in js)
        e = dict(env, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        procs.append(subprocess.Popen(["bash", "-c", script], env=e))
    for p in procs:
        p.wait()
    fs = glob.glob(str(OUT / "*" / f"runs_{PHASE}__*.csv"))
    runs = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    runs.to_csv(OUT / f"runs_{PHASE}_all.csv", index=False)
    tgz = WORK / f"trackf_gate3_pilot_{PID}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(OUT, arcname="gate3")
    push_dir([OUT / f"runs_{PHASE}_all.csv", tgz], BRANCH, f"pilot {PID} runs={len(runs)}/{len(jobs)}")
    status("done" if len(runs) == len(jobs) else "incomplete", {"runs": len(runs), "expected": len(jobs)})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        status("failed", {"ok": False, "error": str(e)[:500]}); sys.exit(1)
