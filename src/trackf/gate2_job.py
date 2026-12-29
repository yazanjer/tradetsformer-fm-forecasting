"""Gate 2 job: restore Gate 1 cache, build panel, run baselines in parallel workers, push results."""
import json, os, subprocess, sys, tarfile, time, datetime, glob
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trackf.data.gate1_job import push_dir, sh, STORE, WORK  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BRANCH = os.environ.get("RESULT_BRANCH", "r/gate2-baselines"); STATUS = os.environ.get("STATUS_BRANCH", "r/status-gate2-baselines")
T0 = time.time()
PHASE = os.environ.get("PHASE", "val")
OUT = WORK / "gate2"
WORKERS = int(os.environ.get("WORKERS", "4"))
SMOKE = os.environ.get("SMOKE") == "1"


def status(state, extra=None):
    s = {"job": "gate2-baselines", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3),
         "commit": sh("git rev-parse HEAD", cwd=ROOT).stdout.strip()}
    s.update(extra or {}); p = WORK / "status2.json"; p.write_text(json.dumps(s, indent=1))
    push_dir([p], STATUS, f"status {state}"); print("STATUS", json.dumps(s), flush=True)


def restore_cache():
    d = WORK / "g1"
    sh(f"rm -rf {d} && cp -r {STORE}/r/gate1-pull {d}")
    with tarfile.open(d / "trackf_gate1_comtrade_raw.tar.gz") as t:
        t.extractall(WORK, filter="data")
    return WORK / "comtrade_cache"


def results_bundle():
    files = sorted(glob.glob(str(OUT / "*.csv")))
    fs = glob.glob(str(OUT / "*" / f"runs_{PHASE}__*.csv"))
    runs = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    runs.to_csv(OUT / f"runs_{PHASE}_all.csv", index=False)
    tgz = WORK / f"trackf_gate2_baselines_{PHASE}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(OUT, arcname="gate2")
    return [OUT / f"runs_{PHASE}_all.csv", OUT / "panel_meta.csv", tgz]


def main():
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = [l for l in freeze.splitlines() if l.split("==")[0].lower() in ("torch", "neuralforecast", "statsforecast", "prophet", "pandas", "numpy", "utilsforecast", "pytorch-lightning", "lightning")]
    status("started", {"python": sys.version.split()[0], "packages": keep})
    cache = restore_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "trackf.panel", str(cache), str(ROOT / "configs/gate2/panel.json"), str(OUT)], env=env, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    bcfg = json.loads((ROOT / os.environ.get("BASELINES_CFG", "configs/gate2/baselines.json")).read_text())
    common = ["--panel", str(OUT / "panel.parquet"), "--meta", str(OUT / "panel_meta.csv"), "--phase", PHASE]
    extra = ["--max-steps", "20", "--series-limit", "6"] if SMOKE else []
    seeds = bcfg["seeds"][:1] if SMOKE else ([int(x) for x in os.environ["DEEP_SEEDS"].split(",")] if os.environ.get("DEEP_SEEDS") else bcfg["seeds"])
    # statistical models: one process using all cores
    stat = subprocess.Popen([sys.executable, "-m", "trackf.models.baselines", *common, "--out", str(OUT / "stat"),
                             "--models", os.environ.get("STAT_MODELS", ",".join(bcfg["statistical"])), "--n-jobs", str(os.cpu_count()), *extra], env=env)
    stat.wait()
    status("stat_done", {"rc": stat.returncode})
    # deep models: (model, seed) jobs spread over workers
    deep = [m for m in bcfg["deep"] if m in os.environ.get("DEEP_MODELS", ",".join(bcfg["deep"])).split(",")]
    jobs = [(m, s) for m in deep for s in seeds]
    per = [jobs[i::WORKERS] for i in range(WORKERS)]
    threads = max(1, (os.cpu_count() or 4) // WORKERS)
    procs = []
    for i, js in enumerate(per):
        if not js:
            continue
        script = ";".join(
            f"{sys.executable} -m trackf.models.baselines {' '.join(common)} --out {OUT}/w{i} --models {m} --seeds {s} --n-jobs {threads} {' '.join(extra)}"
            for m, s in js)
        e = dict(env, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TORCH_NUM_THREADS=str(threads))
        procs.append(subprocess.Popen(["bash", "-c", script], env=e))
    last = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        if time.time() - last > 1200:
            files = results_bundle(); push_dir(files, BRANCH, "checkpoint"); status("running", {"done_runs": len(pd.read_csv(OUT / f"runs_{PHASE}_all.csv"))}); last = time.time()
    files = results_bundle()
    n = len(pd.read_csv(OUT / f"runs_{PHASE}_all.csv"))
    expected = len(os.environ.get("STAT_MODELS", ",".join(bcfg["statistical"])).split(",")) + len(jobs)
    push_dir(files, BRANCH, f"final runs={n}/{expected}")
    status("done" if n == expected else "incomplete", {"runs": n, "expected": expected, "smoke": SMOKE})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        status("failed", {"ok": False, "error": str(e)[:500]}); sys.exit(1)
