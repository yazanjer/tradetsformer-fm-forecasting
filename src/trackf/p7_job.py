"""Pilot P7 job: TimesFM and quantile forecasts (trackf.models.prob_run) for PHASES (default val,test).
TimesFM alone is a baseline reported on the test year regardless of the pilot; ensembles that include TimesFM
are gated on validation (pilot log, P7). Analysis in trackf.eval.p7_analysis.

P5 docstring kept below for reference:

PHASE=val (pilot): backtest phase 'bt' (targets 2022) for AutoETS, AutoARIMA, FM-c2-cov-xl, FM-c2-xl (M1 weights);
FM-c2-cov-xl at context 36 and 72 (M3); THieF base forecasts at k = 1, 3, 12 (M2).
PHASE=test (only after GO and approval): ctx variants and THieF on the test phase (M1 test weights use validation forecasts).
A smoke run (4 series, k = 3) precedes the full run so that a Chronos failure stops early.
"""
import json, os, subprocess, sys, tarfile, time, datetime, glob
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trackf.data.gate1_job import push_dir, sh, STORE, WORK  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PHASES = os.environ.get("PHASES", "val,test").split(",")
PHASE = PHASES[0]
PID = os.environ.get("PILOT_ID", "p7")
BRANCH = f"r/{PID}"; STATUS = f"r/status-{PID}"
OUT = WORK / "p7"; T0 = time.time()


def status(state, extra=None):
    s = {"job": PID, "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3),
         "commit": sh("git rev-parse HEAD", cwd=ROOT).stdout.strip(), "phase": PHASE}
    s.update(extra or {}); p = WORK / "status_p7.json"; p.write_text(json.dumps(s, indent=1))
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
    py = sys.executable
    common = f"--panel {OUT}/panel.parquet --meta {OUT}/panel_meta.csv"
    aux = f"--aux {WORK}/aux"
    sm = subprocess.run(f"{py} -m trackf.models.prob_run {common} {aux} --out {OUT}/smoke --phase val --parts timesfm,chronos --series-limit 4 --n-jobs 2",
                        shell=True, env=env, capture_output=True, text=True)
    print(sm.stdout[-800:], sm.stderr[-2500:], flush=True)
    if sm.returncode != 0:
        status("failed", {"ok": False, "error": "smoke: " + sm.stderr[-600:]}); sys.exit(1)
    status("smoke_ok")
    ncpu = os.cpu_count() or 8
    th = max(1, ncpu // (2 * len(PHASES)))
    lanes = []
    for ph in PHASES:
        lanes.append(f"{py} -m trackf.models.prob_run {common} {aux} --out {OUT}/{ph} --phase {ph} --parts timesfm,chronos --n-jobs {th}")
        lanes.append(f"{py} -m trackf.models.prob_run {common} {aux} --out {OUT}/{ph}_stat --phase {ph} --parts stat --n-jobs {th}")
    e = dict(env, OMP_NUM_THREADS=str(th), MKL_NUM_THREADS=str(th))
    procs = [subprocess.Popen(["bash", "-c", x], env=e) for x in lanes]
    rcs = [p.wait() for p in procs]
    fcs = sorted(Path(p).name for p in glob.glob(str(OUT / "*" / "fc_*.parquet")))
    tgz = WORK / f"trackf_{PID}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        for sub in [x for ph in PHASES for x in (ph, ph + "_stat")]:
            if (OUT / sub).exists():
                t.add(OUT / sub, arcname=f"p7/{sub}")
        t.add(OUT / "panel_meta.csv", arcname="p7/panel_meta.csv")
    man = WORK / f"manifest_{PID}.json"; man.write_text(json.dumps({"rcs": rcs, "files": fcs}, indent=1))
    push_dir([tgz, man], BRANCH, f"{PID} lanes rc={rcs} files={len(fcs)}")
    status("done" if all(rc == 0 for rc in rcs) else "incomplete", {"rcs": rcs, "n_files": len(fcs)})


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        import traceback; traceback.print_exc()
        status("failed", {"ok": False, "error": str(ex)[:500]}); sys.exit(1)
