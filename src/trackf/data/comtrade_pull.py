"""Quota-respecting, resumable pull of UN Comtrade partner-reported (mirror) flows with Iraq.

Uses the keyless public preview endpoint only (one period per call, <= 500 records).
Every response is cached with its request parameters and retrieval timestamp.
"""
import argparse, json, os, re, time, datetime, hashlib
from pathlib import Path

BASE = "https://comtradeapi.un.org/public/v1/preview/C"


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Client:
    def __init__(self, cache_dir, pace=1.0, deadline=None, log=print, http_get=None):
        self.cache = Path(cache_dir) / "raw"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.manifest = Path(cache_dir) / "manifest.jsonl"
        self.pace = pace
        self.deadline = deadline
        self.log = log
        self.new_calls = 0
        self.quota_waits = 0
        if http_get is None:
            import requests
            http_get = lambda url, params: requests.get(url, params=params, timeout=90)
        self.http_get = http_get

    @staticmethod
    def key(freq, params):
        p = "_".join(f"{k}={params[k]}" for k in sorted(params))
        return f"{freq}__" + re.sub(r"[^A-Za-z0-9=_.-]", "-", p)

    def out_of_time(self):
        return self.deadline is not None and time.time() > self.deadline

    def get(self, freq, params):
        """Return cached record or fetch. Returns dict with status, data (list) or None if out of time."""
        k = self.key(freq, params)
        f = self.cache / f"{k}.json"
        if f.exists():
            return json.loads(f.read_text())
        url = f"{BASE}/{freq}/HS"
        attempt = 0
        while True:
            if self.out_of_time():
                return None
            try:
                r = self.http_get(url, params)
                status, text = r.status_code, r.text
            except Exception as e:  # network error
                status, text = -1, str(e)[:300]
            if status == 403 and "quota" in text.lower():
                m = re.search(r"(\d+):(\d+):(\d+)", text)
                wait = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + 30) if m else 900
                self.quota_waits += 1
                self.log(f"QUOTA wait {wait}s ({utcnow()})")
                if self.deadline is not None and time.time() + wait > self.deadline:
                    return None
                time.sleep(wait)
                continue
            if status in (429, -1) or status >= 500:
                attempt += 1
                if attempt > 6:
                    break
                time.sleep(min(300, 10 * 2 ** attempt))
                continue
            break
        try:
            body = json.loads(text)
        except Exception:
            body = {"_text": text[:2000]}
        rec = {"freq": freq, "url": url, "params": params, "retrieved_utc": utcnow(), "status": status,
               "data": body.get("data") if isinstance(body, dict) else None,
               "error": None if status == 200 else (body.get("error") if isinstance(body, dict) else None) or text[:300]}
        if status in (200, 400, 404):  # cache definitive answers only
            f.write_text(json.dumps(rec))
            with open(self.manifest, "a") as fh:
                fh.write(json.dumps({"key": k, "status": status, "n": len(rec["data"] or []), "t": rec["retrieved_utc"]}) + "\n")
        self.new_calls += 1
        time.sleep(self.pace)
        return rec


def plan_and_pull(cfg, client, on_checkpoint=None, smoke=False):
    iraq, last = cfg["partner_iraq"], cfg["last_year"]
    done_all = True
    last_ck = client.new_calls

    def ck():
        nonlocal last_ck
        if on_checkpoint and client.new_calls - last_ck >= cfg["checkpoint_every"]:
            on_checkpoint(); last_ck = client.new_calls

    for s in cfg["monthly_series"]:
        for fl in s["flows"]:
            # scan for first year with data (June TOTAL)
            first = None
            for y in range(s["earliest_year"], last + 1):
                rec = client.get("M", {"reporterCode": s["reporter"], "partnerCode": iraq, "period": f"{y}{cfg['scan_month']:02d}", "cmdCode": "TOTAL", "flowCode": fl})
                if rec is None:
                    return False
                if rec["status"] == 200 and rec["data"]:
                    first = y; break
                ck()
            if first is None:
                client.log(f"SERIES {s['name']}_{fl}: no monthly data found")
                continue
            start = max(s["earliest_year"], first - 1)
            months = [(y, m) for y in range(start, last + 1) for m in range(1, 13)]
            if smoke:
                months = months[-2:]
            for y, m in months:
                rec = client.get("M", {"reporterCode": s["reporter"], "partnerCode": iraq, "period": f"{y}{m:02d}", "cmdCode": cfg["monthly_cmd"], "flowCode": fl})
                if rec is None:
                    return False
                ck()
            client.log(f"SERIES {s['name']}_{fl}: months {start}-{last} done (new calls so far {client.new_calls})")
    for s in cfg["annual_series"]:
        for fl in s["flows"]:
            years = range(s["earliest_year"], last + 1)
            if smoke:
                years = list(years)[-1:]
            for y in years:
                rec = client.get("A", {"reporterCode": s["reporter"], "partnerCode": iraq, "period": str(y), "cmdCode": s["cmd"], "flowCode": fl})
                if rec is None:
                    return False
                ck()
            client.log(f"SERIES {s['name']}_{fl} annual done")
    ir = cfg["iraq_reported_annual"]
    years = range(ir["earliest_year"], last + 1)
    if smoke:
        years = list(years)[-1:]
    for y in years:
        rec = client.get("A", {"reporterCode": ir["reporter"], "partnerCode": ir["partner"], "period": str(y), "cmdCode": ir["cmd"]})
        if rec is None:
            return False
        ck()
    client.log("SERIES IRQ_reported annual done")
    return done_all


def coverage(cache_dir):
    """Summarise cached responses: months with data and chapters per monthly series."""
    cov = {}
    for f in sorted((Path(cache_dir) / "raw").glob("*.json")):
        r = json.loads(f.read_text())
        p = r["params"]
        if r["status"] != 200:
            continue
        cmd = p.get("cmdCode")
        name = f"{r['freq']}_{p['reporterCode']}_{p['partnerCode']}_{p.get('flowCode','all')}_{cmd}"
        c = cov.setdefault(name, {"periods_with_data": [], "periods_empty": [], "chapters": set(), "value_usd": 0.0})
        d = r["data"] or []
        (c["periods_with_data"] if d else c["periods_empty"]).append(p["period"])
        for x in d:
            if cmd == "AG2":
                c["chapters"].add(x.get("cmdCode"))
            c["value_usd"] += float(x.get("primaryValue") or 0)
    out = {}
    for k, c in cov.items():
        pw = sorted(c["periods_with_data"])
        out[k] = {"n_with_data": len(pw), "n_empty": len(c["periods_empty"]), "first": pw[0] if pw else None,
                  "last": pw[-1] if pw else None, "n_chapters": len(c["chapters"]), "value_usd_total": c["value_usd"]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--max-hours", type=float, default=24)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    cl = Client(a.cache_dir, pace=cfg["pace_seconds"], deadline=time.time() + a.max_hours * 3600)
    ok = plan_and_pull(cfg, cl, smoke=a.smoke)
    print(json.dumps({"complete": ok, "new_calls": cl.new_calls}))
