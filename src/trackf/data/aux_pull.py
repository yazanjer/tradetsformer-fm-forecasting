"""Download public auxiliary sources (WDI, IMF IMTS, FRED, EIA, GPR) as raw files with a manifest."""
import json, datetime, sys
from pathlib import Path
import requests

WDI = ["TM.VAL.MRCH.CD.WT", "TX.VAL.MRCH.CD.WT", "NE.IMP.GNFS.CD", "NE.EXP.GNFS.CD", "PA.NUS.FCRF", "FP.CPI.TOTL", "NY.GDP.MKTP.CD"]
FILES = {
    "fred_DCOILBRENTEU.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU",
    "fred_CPIAUCSL.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL",
    "eia_RBRTEd.xls": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls",
    "gpr_data_gpr_export.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "imf_imts_irq_from2000.json": "https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/IMTS/+/IRQ.*.*.*?startPeriod=2000",
}


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    man = []
    for ind in WDI:
        url = f"https://api.worldbank.org/v2/country/IRQ/indicator/{ind}"
        try:
            r = requests.get(url, params={"format": "json", "per_page": 200, "date": "1995:2025"}, timeout=120)
            (out / f"wdi_{ind}.json").write_bytes(r.content)
            man.append({"file": f"wdi_{ind}.json", "url": r.url, "status": r.status_code, "bytes": len(r.content)})
        except Exception as e:
            man.append({"file": f"wdi_{ind}.json", "url": url, "status": -1, "error": str(e)[:200]})
    for name, url in FILES.items():
        try:
            r = requests.get(url, timeout=300)
            (out / name).write_bytes(r.content)
            man.append({"file": name, "url": url, "status": r.status_code, "bytes": len(r.content)})
        except Exception as e:
            man.append({"file": name, "url": url, "status": -1, "error": str(e)[:200]})
    for m in man:
        m["retrieved_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (out / "aux_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps([(m["file"], m["status"]) for m in man]))


if __name__ == "__main__":
    main(sys.argv[1])
