"""TradeTSFormer: patch-based transformer for the mirror panel.

Per series and origin: the last `input_size` months of log1p(y) are normalised per window (RevIN-style),
split into overlapping patches, and embedded together with (i) trade-specific calendar features (Gregorian
month, Iraqi fiscal quarter, Hijri Ramadan/Eid shares), (ii) lagged log Brent (past months only) and (iii)
learnable partner, flow and commodity embeddings. A transformer encoder processes the patch tokens; a
cross-series attention block lets all series at the same origin exchange information; a linear head outputs
`h` normalised steps, which are de-normalised. Known future calendar features enter through a dedicated token.

Loss: MAE in normalised space + lambda_peak * peak-weighted MAE (+ lambda_agg * annual-total term, ablation).
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CAL_COLS = ["ramadan", "eid_fitr", "eid_adha", "month_sin", "month_cos", "quarter_end", "year_end"]


class Data:
    """Dense arrays: Y[n_series, T] (log1p, NaN outside availability), calendar[T, C], brent[T]."""

    def __init__(self, panel, meta, calendar, brent, train_end, prior=None, H=12):
        self.ids = meta.unique_id.tolist()
        self.ds = pd.date_range(panel.ds.min(), panel.ds.max(), freq="MS")
        piv = panel.pivot(index="unique_id", columns="ds", values="y").reindex(index=self.ids, columns=self.ds)
        self.Y = np.log1p(piv.values.clip(min=0))
        cal = calendar.set_index("ds").reindex(self.ds)
        self.C = cal[CAL_COLS].values.astype(np.float32)
        b = brent.set_index("ds").reindex(self.ds)["brent"].ffill().bfill()
        lb = np.log(b.values)
        tr = lb[: list(self.ds).index(pd.Timestamp(train_end + "-01")) + 1]  # scaling statistics from training months only
        self.B = ((lb - tr.mean()) / tr.std()).astype(np.float32)
        self.partner = pd.Categorical(meta.partner).codes
        self.flow = pd.Categorical(meta.flow).codes
        self.kind = pd.Categorical(meta.kind).codes
        self.n_partner, self.n_flow, self.n_kind = self.partner.max() + 1, self.flow.max() + 1, self.kind.max() + 1
        self.is_total = (meta.kind == "TOTAL").values
        self.t_index = {d: i for i, d in enumerate(self.ds)}
        self.P = None
        if prior is not None:  # P[i, t, k] = prior log forecast for series i, origin t, step k+1
            self.P = np.full((len(self.ids), len(self.ds), H), np.nan, dtype=np.float32)
            pi = {u: i for i, u in enumerate(self.ids)}
            pr = prior[prior.unique_id.isin(pi) & prior.origin.isin(self.t_index)].copy()
            pr["k"] = ((pr.ds.dt.year - pr.origin.dt.year) * 12 + pr.ds.dt.month - pr.origin.dt.month - 1).astype(int)
            pr = pr[(pr.k >= 0) & (pr.k < H)]
            self.P[pr.unique_id.map(pi).values, pr.origin.map(self.t_index).values, pr.k.values] = pr.prior.values

    def batch(self, origin_idx, L, H, with_target=True):
        """All series with a complete input window (and target window if requested) at one origin."""
        s, e = origin_idx - L + 1, origin_idx + 1
        x = self.Y[:, s:e]
        ok = ~np.isnan(x).any(1)
        if self.P is not None:
            ok &= ~np.isnan(self.P[:, origin_idx, :]).any(1)
        if with_target:
            y = self.Y[:, e:e + H]
            ok &= (y.shape[1] == H) & ~np.isnan(y).any(1)
        idx = np.where(ok)[0]
        out = {"idx": idx, "x": torch.tensor(x[idx], dtype=torch.float32),
               "cal_past": torch.tensor(self.C[s:e]), "cal_fut": torch.tensor(self.C[e:e + H]),
               "brent": torch.tensor(self.B[s:e]),
               "partner": torch.tensor(self.partner[idx], dtype=torch.long),
               "flow": torch.tensor(self.flow[idx], dtype=torch.long),
               "kind": torch.tensor(self.kind[idx], dtype=torch.long),
               "is_total": torch.tensor(self.is_total[idx])}
        if self.P is not None:
            out["prior"] = torch.tensor(self.P[idx, origin_idx, :], dtype=torch.float32)
        if with_target:
            out["y"] = torch.tensor(self.Y[idx, e:e + H], dtype=torch.float32)
        return out


class TradeTSFormer(nn.Module):
    def __init__(self, cfg, n_partner, n_flow, n_kind, n_cal):
        super().__init__()
        self.cfg = c = cfg
        L, P, S, d, H = c["input_size"], c["patch_len"], c["stride"], c["d_model"], c["h"]
        self.n_patch = (L - P) // S + 1
        in_dim = P * (1 + (1 if c["use_brent"] else 0))
        self.patch = nn.Linear(in_dim, d)
        self.cal_past = nn.Linear(P * n_cal, d) if c["use_calendar"] else None
        self.cal_fut = nn.Linear(H * n_cal, d) if c["use_calendar"] else None
        self.pos = nn.Parameter(torch.zeros(1, self.n_patch + 2, d))
        if c["use_id_embeddings"]:
            self.e_partner, self.e_flow, self.e_kind = nn.Embedding(n_partner, d), nn.Embedding(n_flow, d), nn.Embedding(n_kind, d)
        layer = nn.TransformerEncoderLayer(d, c["n_heads"], 4 * d, c["dropout"], batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, c["n_layers"])
        self.cross = nn.MultiheadAttention(d, c["n_heads"], dropout=c["dropout"], batch_first=True) if c["use_cross_series"] else None
        self.norm = nn.RMSNorm(d)
        self.skip = c.get("skip", "none")
        self.use_prior = c.get("use_prior", False)
        if self.use_prior:
            self.prior_tok = nn.Linear(H, d)
            self.pos = nn.Parameter(torch.zeros(1, self.n_patch + 3, d))
        n_tok = self.n_patch + 2 + (1 if self.use_prior else 0)
        self.head = nn.Linear(n_tok * d, H)
        if self.skip != "none" or self.use_prior:
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)  # start from the skip/prior forecast

    def forward(self, b):
        c = self.cfg; L, P, S = c["input_size"], c["patch_len"], c["stride"]
        x = b["x"]                                          # [N, L] log1p
        mu = x.mean(1, keepdim=True); sd = x.std(1, keepdim=True).clamp_min(0.05)
        z = (x - mu) / sd
        N = z.shape[0]
        parts = [z]
        if c["use_brent"]:
            parts.append(b["brent"].unsqueeze(0).expand(N, L))
        feats = torch.stack(parts, -1)                      # [N, L, F]
        tok = []
        for k in range(self.n_patch):
            seg = feats[:, k * S:k * S + P, :].reshape(N, -1)
            t = self.patch(seg)
            if self.cal_past is not None:
                t = t + self.cal_past(b["cal_past"][k * S:k * S + P].reshape(1, -1))
            tok.append(t)
        tok = torch.stack(tok, 1)                           # [N, n_patch, d]
        idt = torch.zeros(N, 1, tok.shape[-1])
        if c["use_id_embeddings"]:
            idt = (self.e_partner(b["partner"]) + self.e_flow(b["flow"]) + self.e_kind(b["kind"])).unsqueeze(1)
        fut = torch.zeros(N, 1, tok.shape[-1])
        if self.cal_fut is not None:
            fut = self.cal_fut(b["cal_fut"].reshape(1, -1)).expand(N, -1).unsqueeze(1)
        extra = []
        if self.use_prior:
            zp = (b["prior"] - mu) / sd
            extra = [self.prior_tok(zp).unsqueeze(1)]
        h = torch.cat([idt, tok, fut] + extra, 1) + self.pos
        h = self.encoder(h)
        if self.cross is not None and N > 1:                # cross-series attention on the identity token
            q = h[:, :1, :].transpose(0, 1)                 # [1, N, d]
            a, _ = self.cross(q, q, q)
            h = torch.cat([h[:, :1, :] + a.transpose(0, 1), h[:, 1:, :]], 1)
        h = self.norm(h)
        out = self.head(h.reshape(N, -1))                   # normalised forecasts (or corrections)
        H = c["h"]
        if self.use_prior:
            out = out + zp
        elif self.skip == "seasonal":                        # seasonal-naive skip: same month last year
            out = out + z[:, L - 12:L][:, [k % 12 for k in range(H)]]
        return out * sd + mu, mu, sd


def loss_fn(pred, b, mu, sd, cfg, agg_target=None):
    zt = (b["y"] - mu) / sd; zp = (pred - mu) / sd
    err = (zp - zt).abs()
    loss = err.mean()
    if cfg["lambda_peak"] > 0:
        w = 1.0 + zt.abs()
        loss = loss + cfg["lambda_peak"] * (w * err).mean()
    if cfg["lambda_agg"] > 0 and agg_target is not None:
        m = b["is_total"] & torch.isfinite(agg_target)
        if m.any():
            s = torch.log(torch.expm1(pred[m]).clamp_min(1.0).sum(1))
            loss = loss + cfg["lambda_agg"] * (s - torch.log(agg_target[m])).abs().mean()
    return loss


def annual_targets(data, origin_idx, H, wdi_share):
    """For December origins: coverage-adjusted Iraq-level annual total for the next calendar year (training years only)."""
    d = data.ds[origin_idx]
    tgt = torch.full((len(data.ids),), float("nan"))
    if d.month == 12 and wdi_share is not None:
        yr = d.year + 1
        for i, u in enumerate(data.ids):
            v = wdi_share.get((u, yr))
            if v is not None:
                tgt[i] = v
    return tgt


def train_and_forecast(panel, meta, calendar, brent, cfg, phase, seed, wdi_share=None, log=print, prior=None):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = Data(panel, meta, calendar, brent, phase["train_end"], prior if cfg.get("use_prior") else None, cfg["h"])
    L, H = cfg["input_size"], cfg["h"]
    train_end = data.t_index[pd.Timestamp(phase["train_end"] + "-01")]
    train_origins = [t for t in range(L - 1, train_end - H + 1)]
    model = TradeTSFormer(cfg, data.n_partner, data.n_flow, data.n_kind, len(CAL_COLS))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"])
    rng = np.random.default_rng(seed)
    model.train()
    for step in range(cfg["steps"]):
        opt.zero_grad()
        tot = 0.0
        for t in rng.choice(train_origins, size=cfg["batch_origins"], replace=False):
            b = data.batch(int(t), L, H)
            if len(b["idx"]) == 0:
                continue
            pred, mu, sd = model(b)
            agg = annual_targets(data, int(t), H, wdi_share)[b["idx"]] if cfg["lambda_agg"] > 0 else None
            l = loss_fn(pred, b, mu, sd, cfg, agg) / cfg["batch_origins"]
            l.backward(); tot += float(l)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 250 == 0:
            log(f"step {step} loss {tot:.4f}")
    model.eval()
    a, z = phase["origins"]
    rows = []
    with torch.no_grad():
        for o in pd.date_range(pd.Timestamp(a + "-01"), pd.Timestamp(z + "-01"), freq="MS"):
            oi = data.t_index[o]
            b = data.batch(oi, L, H, with_target=False)
            # future calendar is deterministic; pad if beyond the panel end
            if b["cal_fut"].shape[0] < H:
                cal = pd.read_csv(Path(__file__).resolve().parents[3] / "data_static/calendar_monthly.csv", parse_dates=["ds"]).set_index("ds")
                fut = pd.date_range(o + pd.DateOffset(months=1), periods=H, freq="MS")
                b["cal_fut"] = torch.tensor(cal.reindex(fut)[CAL_COLS].values, dtype=torch.float32)
            pred, _, _ = model(b)
            fut_ds = pd.date_range(o + pd.DateOffset(months=1), periods=H, freq="MS")
            p = np.clip(np.expm1(pred.numpy()), 0, None)
            for j, i in enumerate(b["idx"]):
                rows.append(pd.DataFrame({"unique_id": data.ids[i], "ds": fut_ds, "origin": o, "h": np.arange(1, H + 1), "yhat": p[j]}))
    return pd.concat(rows, ignore_index=True)
