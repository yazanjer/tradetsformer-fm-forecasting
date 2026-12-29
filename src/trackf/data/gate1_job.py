"""Data job: auxiliary downloads and the Comtrade pull, with checkpoints in the local result store ($WORK/results)."""
import json, os, subprocess, sys, tarfile, time, datetime
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trackf.data.comtrade_pull import Client, plan_and_pull, coverage  # noqa: E402

WORK = Path(os.environ.get("WORK", "/workspace"))
BRANCH = os.environ.get("RESULT_BRANCH", "r/gate1-pull")
STATUS_BRANCH = os.environ.get("STATUS_BRANCH", "r/status-gate1-pull")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "24"))
SMOKE = os.environ.get("SMOKE") == "1"
CACHE = WORK / "cache"
AUX = WORK / "aux"
T0 = time.time()


def sh(cmd, cwd=None, check=True):
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check, capture_output=True, text=True)


STORE = WORK / "results"   # one folder per result set, e.g. $WORK/results/r/gate1-pull


def push_dir(src_files, branch, message):
    """Copy the files of a result set to the local store (the other jobs read them from there)."""
    d = STORE / branch
    d.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        sh(f"cp -r {f} {d}/")
    print("SAVED", branch, message)


def status(state, extra=None):
    s = {"job": "gate1-pull", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3)}
    s.update(extra or {})
    p = WORK / "status.json"; p.write_text(json.dumps(s, indent=1))
    push_dir([p], STATUS_BRANCH, f"status {state}")
    print("STATUS", json.dumps(s))


def pack():
    tgz = WORK / "trackf_gate1_comtrade_raw.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(CACHE, arcname="comtrade_cache")
    cov = coverage(CACHE)
    (WORK / "coverage.json").write_text(json.dumps(cov, indent=1))
    return tgz


def checkpoint(client):
    tgz = pack()
    push_dir([tgz, WORK / "coverage.json"], BRANCH, f"checkpoint {client.new_calls} new calls")
    status("running", {"new_calls": client.new_calls, "cached": len(list((CACHE / 'raw').glob('*.json'))), "quota_waits": client.quota_waits})


def restore():
    d = WORK / "restore"
    r = sh(f"rm -rf {d} && cp -r {STORE / BRANCH} {d}", check=False)
    tgz = d / "trackf_gate1_comtrade_raw.tar.gz"
    if r.returncode == 0 and tgz.exists():
        with tarfile.open(tgz) as t:
            t.extractall(WORK, filter="data")
        sh(f"rm -rf {CACHE} && mv {WORK}/comtrade_cache {CACHE}")
        print("RESTORED", len(list((CACHE / 'raw').glob('*.json'))))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    restore()
    status("started")
    from trackf.data import aux_pull
    aux_pull.main(AUX)
    cfg = json.loads((Path(__file__).resolve().parents[3] / "configs/data/gate1_pull.json").read_text())
    client = Client(CACHE, pace=cfg["pace_seconds"], deadline=T0 + (MAX_HOURS - 0.4) * 3600)
    ok = plan_and_pull(cfg, client, on_checkpoint=lambda: checkpoint(client), smoke=SMOKE)
    tgz = pack()
    auxtgz = WORK / "trackf_gate1_aux_raw.tar.gz"
    with tarfile.open(auxtgz, "w:gz") as t:
        t.add(AUX, arcname="aux")
    push_dir([tgz, auxtgz, WORK / "coverage.json"], BRANCH, f"final complete={ok} new_calls={client.new_calls}")
    status("done" if ok else "incomplete", {"complete": ok, "new_calls": client.new_calls, "quota_waits": client.quota_waits,
                                            "cached": len(list((CACHE / 'raw').glob('*.json')))})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        try:
            status("failed", {"ok": False, "error": str(e)[:500]})
        except Exception:
            pass
        sys.exit(1)
