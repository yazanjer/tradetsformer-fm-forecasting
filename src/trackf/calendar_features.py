"""Deterministic monthly calendar features: Gregorian month, Iraqi fiscal quarter end, and Hijri-calendar
event shares (Ramadan, Eid al-Fitr, Eid al-Adha) computed with the Umm al-Qura calendar (hijridate)."""
import numpy as np
import pandas as pd


def hijri_month_shares(start="1995-01-01", end="2026-12-31"):
    from hijridate import Gregorian
    days = pd.date_range(start, end, freq="D")
    rows = []
    for d in days:
        h = Gregorian(d.year, d.month, d.day).to_hijri()
        rows.append((d, h.month == 9, h.month == 10 and h.day <= 3, h.month == 12 and 10 <= h.day <= 13))
    df = pd.DataFrame(rows, columns=["date", "ramadan", "eid_fitr", "eid_adha"])
    df["ds"] = df.date.dt.to_period("M").dt.to_timestamp()
    m = df.groupby("ds")[["ramadan", "eid_fitr", "eid_adha"]].mean().reset_index()
    m["month_sin"] = np.sin(2 * np.pi * m.ds.dt.month / 12)
    m["month_cos"] = np.cos(2 * np.pi * m.ds.dt.month / 12)
    m["quarter_end"] = m.ds.dt.month.isin([3, 6, 9, 12]).astype(float)
    m["year_end"] = (m.ds.dt.month == 12).astype(float)
    return m


if __name__ == "__main__":
    import sys
    m = hijri_month_shares()
    m.to_csv(sys.argv[1], index=False)
    print(m[(m.ds >= "2023-01-01") & (m.ds <= "2023-12-01")].round(3).to_string())
