# Fluxo de compra/venda (taker) minuto a minuto: quem está COMPRANDO e quem está VENDENDO agora, por moeda.
# Dado: velas de 1 minuto da Binance (volume total e volume de compradores agressivos). Teste intradiário, mercado neutro.
import io, json, math, sys, zipfile, os, datetime as dt, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1m/{s}-1m-{y}-{m:02d}.zip"
SYMS = ("BTC ETH BNB SOL XRP DOGE ADA TRX AVAX LINK DOT LTC BCH ATOM UNI ETC XLM NEAR FIL APT ARB OP INJ SUI AAVE MKR RUNE SAND MANA AXS").split()
SYMS = [s + "USDT" for s in SYMS]
M = 60000; G = 15           # grade de decisão: a cada 15 min
LOOK = [15, 60]; HOLD = [15, 60, 240]; CUSTOS = [0.08, 0.16]

def meses(ini, fim):
    y, m = ini
    while (y, m) <= fim:
        yield y, m; m += 1
        if m > 12: y, m = y + 1, 1

def baixar(a):
    s, y, m = a
    try:
        with urllib.request.urlopen(URL.format(s=s, y=y, m=m), timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4, 7, 10], skiprows=lambda i: False)
        df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
        t = df[0].values.astype(np.int64); t = np.where(t > 10**14, t // 1000, t)
        return s, y, m, t, df[4].values, df[7].values, df[10].values
    except Exception:
        return s, y, m, None, None, None, None

def carregar(ini, fim):
    t0 = int(dt.datetime(ini[0], ini[1], 1, tzinfo=dt.UTC).timestamp() * 1000)
    ny, nm = (fim[0] + (fim[1] == 12), fim[1] % 12 + 1)
    t1 = int(dt.datetime(ny, nm, 1, tzinfo=dt.UTC).timestamp() * 1000); N = (t1 - t0) // M
    C = np.full((len(SYMS), N), np.nan, np.float32); V = np.zeros((len(SYMS), N), np.float32); B = np.zeros((len(SYMS), N), np.float32)
    ix = {s: k for k, s in enumerate(SYMS)}
    with ThreadPoolExecutor(8) as ex:
        for s, y, m, t, c, v, b in ex.map(baixar, [(s, y, m) for s in SYMS for y, m in meses(ini, fim)]):
            if t is None: continue
            i = (t - t0) // M; ok = (i >= 0) & (i < N); k = ix[s]
            C[k, i[ok]] = c[ok]; V[k, i[ok]] = v[ok]; B[k, i[ok]] = b[ok]
    return t0, C, V, B

def avaliar(t0, C, V, B):
    nc, N = C.shape; idx = np.arange(0, N - 1 - max(HOLD) - 2, G); idx = idx[idx >= 1440 * 2]; ng = len(idx)
    Cf = np.where(np.isfinite(C), C, np.nan).astype(np.float64)
    cv = np.cumsum(V, axis=1, dtype=np.float64); cb = np.cumsum(B, axis=1, dtype=np.float64)
    out = {}; btc = Cf[0]
    for L in LOOK:
        v = cv[:, idx] - cv[:, idx - L]; b = cb[:, idx] - cb[:, idx - L]
        with np.errstate(all="ignore"): r = (2 * b - v) / v          # fluxo líquido: -1 (só venda agressiva) a +1 (só compra agressiva)
        # z-score contra o próprio histórico de 1 dia (96 passos de 15 min)
        c1 = np.nancumsum(np.nan_to_num(r), axis=1); c2 = np.nancumsum(np.nan_to_num(r) ** 2, axis=1); W = 96
        mu = np.full_like(r, np.nan); sd = np.full_like(r, np.nan)
        mu[:, W:] = (c1[:, W:] - c1[:, :-W]) / W; sd[:, W:] = np.sqrt(np.maximum((c2[:, W:] - c2[:, :-W]) / W - mu[:, W:] ** 2, 1e-12))
        z = (r - mu) / sd; z = np.where(np.isfinite(z), z, 0.0)
        order = np.argsort(z, axis=0); q = 3
        low, high = order[:q], order[-q:]
        for h in HOLD:
            e = idx + 1; x = e + h
            with np.errstate(all="ignore"): R = Cf[:, x] / Cf[:, e] - 1
            cols = np.arange(ng)
            a = np.nanmean(R[high, cols], axis=0); bb = np.nanmean(R[low, cols], axis=0)
            g = (a - bb) / 2 * 100                                     # FLUXO_MOMENTUM: compra quem mais é comprado, vende quem mais é vendido
            ok = np.isfinite(g)
            out[(L, h)] = (g, ok)
    # regime do BTC (14 dias em passos de 15 min = 1344)
    reg = np.full(ng, "lateral", dtype=object)
    for i in range(ng):
        j = idx[i]
        if j >= 14 * 1440:
            ch = btc[j] / btc[j - 14 * 1440] - 1
            reg[i] = "subindo" if ch > .05 else "caindo" if ch < -.05 else "lateral"
    corte = int(ng * 2 / 3)
    res = []
    for (L, h), (g, ok) in out.items():
        for nome, sinal in (("FLUXO_SEGUE", 1), ("FLUXO_CONTRA", -1)):
            def st(sel, z):
                x = (sinal * g)[sel & ok]; n = len(x)
                if n < 200: return None
                neff = max(n / max(h / G, 1), 1); ic = z * x.std() / math.sqrt(neff)
                rg = {k: (float(x[reg[sel & ok] == k].mean()) if (reg[sel & ok] == k).sum() > 50 else None) for k in ("subindo", "lateral", "caindo")}
                return dict(n_independente=round(neff), bruto_pct=float(x.mean()), ic95_pct=float(ic), liquido_pct=[float(x.mean() - c) for c in CUSTOS], por_regime_btc=rg)
            ar = np.arange(ng); e = st(ar < corte, 3.0); o = st(ar >= corte, 1.96)
            if e and o:
                res.append(dict(estrategia=nome, olhar_min=L, segura_min=h, exploracao=e, holdout=o,
                                achou_na_exploracao=e["liquido_pct"][1] - e["ic95_pct"] > 0, confirmou_no_holdout=o["liquido_pct"][1] - o["ic95_pct"] > 0))
    return sorted(res, key=lambda r: -r["holdout"]["liquido_pct"][1]), dict(
        ini=dt.datetime.fromtimestamp((t0 + idx[0] * M) / 1000, dt.UTC).isoformat(), corte=dt.datetime.fromtimestamp((t0 + idx[corte] * M) / 1000, dt.UTC).isoformat(), fim=dt.datetime.fromtimestamp((t0 + idx[-1] * M) / 1000, dt.UTC).isoformat())

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(7); N = 1440 * 120; nc = len(SYMS)
        C = (100 * np.exp(np.cumsum(rs.normal(0, .0007, (nc, N)), axis=1))).astype(np.float32); V = rs.uniform(1e5, 2e5, (nc, N)).astype(np.float32); B = (V * rs.uniform(.4, .6, (nc, N))).astype(np.float32)
        r, p = avaliar(0, C, V, B); print(p); print([(x["estrategia"], x["olhar_min"], x["segura_min"], round(x["holdout"]["bruto_pct"], 4), x["confirmou_no_holdout"]) for x in r[:6]]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 2, fim[1]) if fim[1] > 1 else (fim[0] - 3, 12)
    t0, C, V, B = carregar(ini, fim); print("moedas com dados:", int(np.isfinite(C).any(axis=1).sum()), flush=True)
    r, p = avaliar(t0, C, V, B)
    res = dict(versao="fluxo 2 anos v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), periodo=p, custos_pct=CUSTOS, resultados=r,
               aviso="30 moedas grandes atuais; decisão a cada 15 min; entrada 1 min depois do sinal; sem funding; exploração=primeiros 2/3 (z=3,0), holdout=último 1/3 (z=1,96)")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/fluxo_2anos.json", "w"), indent=1); print(p)
    for x in r: print(x["estrategia"], "olhar", x["olhar_min"], "segura", x["segura_min"], "expl", round(x["exploracao"]["bruto_pct"], 4), "hold", round(x["holdout"]["bruto_pct"], 4), "liq.16", round(x["holdout"]["liquido_pct"][1], 3), "±", round(x["holdout"]["ic95_pct"], 3), "achou", x["achou_na_exploracao"], "conf", x["confirmou_no_holdout"])
