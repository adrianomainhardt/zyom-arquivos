# Cascata de liquidação (proxy): queda/alta violenta em 15 min, medida em desvios do normal da própria moeda, com volume muito acima do normal.
# Motivo (portão 1): posições alavancadas são fechadas à força a mercado; o preço exagera e depois devolve parte. Quem perde: quem vendeu no fundo forçado.
# Teste: compra depois do "flush" para baixo, vende depois do "squeeze" para cima. Entrada 1 min depois do sinal (atraso), taxa taker 0,10% ida e volta.
import io, json, math, sys, zipfile, os, datetime as dt, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1m/{s}-1m-{y}-{m:02d}.zip"
SYMS = ("BTC ETH BNB SOL XRP DOGE ADA TRX AVAX LINK DOT LTC BCH ATOM UNI ETC XLM NEAR FIL APT ARB OP INJ SUI AAVE MKR RUNE SAND MANA AXS").split()
SYMS = [s + "USDT" for s in SYMS]
M = 60000; KS = [3.0, 4.0, 5.0]; HOLD = [15, 60, 240]; VM = 3.0; CUST = [0.10, 0.20]; LEV = 10; LIQ = 100 / LEV - 0.5; STOP = 2.0; COOL = 60

def meses(ini, fim):
    y, m = ini
    while (y, m) <= fim:
        yield y, m; m += 1
        if m > 12: y, m = y + 1, 1

def baixar(a):
    s, y, m = a
    try:
        with urllib.request.urlopen(URL.format(s=s, y=y, m=m), timeout=120) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 2, 3, 4, 7])
        df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float); t = df[0].values.astype(np.int64); t = np.where(t > 10**14, t // 1000, t)
        return s, t, df[2].values, df[3].values, df[4].values, df[7].values
    except Exception: return s, None, None, None, None, None

def carregar(ini, fim):
    t0 = int(dt.datetime(ini[0], ini[1], 1, tzinfo=dt.UTC).timestamp() * 1000); ny, nm = (fim[0] + (fim[1] == 12), fim[1] % 12 + 1)
    N = (int(dt.datetime(ny, nm, 1, tzinfo=dt.UTC).timestamp() * 1000) - t0) // M
    A = {k: np.full((len(SYMS), N), np.nan, np.float32) for k in "HLCV"}; ix = {s: k for k, s in enumerate(SYMS)}
    with ThreadPoolExecutor(8) as ex:
        for s, t, h, l, c, v in ex.map(baixar, [(s, y, m) for s in SYMS for y, m in meses(ini, fim)]):
            if t is None: continue
            i = (t - t0) // M; ok = (i >= 0) & (i < N); k = ix[s]
            A["H"][k, i[ok]], A["L"][k, i[ok]], A["C"][k, i[ok]], A["V"][k, i[ok]] = h[ok], l[ok], c[ok], v[ok]
    return t0, A

def eventos(t0, A):
    H, L, C, V = A["H"], A["L"], A["C"], A["V"]; nc, N = C.shape; btc = C[0].astype(np.float64); ev = []
    for k in range(nc):
        c = C[k].astype(np.float64)
        if np.isfinite(c).sum() < 50000: continue
        v = np.nan_to_num(V[k].astype(np.float64)); r1 = np.zeros(N); r1[1:] = np.nan_to_num(c[1:] / c[:-1] - 1)
        W = 1440; s1 = np.cumsum(r1); s2 = np.cumsum(r1 ** 2); sd = np.full(N, np.nan); sd[W:] = np.sqrt(np.maximum((s2[W:] - s2[:-W]) / W - ((s1[W:] - s1[:-W]) / W) ** 2, 1e-14))
        r15 = np.full(N, np.nan); r15[15:] = c[15:] / c[:-15] - 1; z = r15 / (sd * math.sqrt(15))
        cv = np.cumsum(v); v15 = np.full(N, np.nan); v15[15:] = cv[15:] - cv[:-15]; vd = np.full(N, np.nan); vd[W:] = (cv[W:] - cv[:-W]) / W * 15
        vr = v15 / vd
        for k_s in KS:
            for side, sel in (("flush", (z <= -k_s) & (vr >= VM)), ("squeeze", (z >= k_s) & (vr >= VM))):
                idx = np.where(sel & np.isfinite(z))[0]; last = -10**9
                for t in idx:
                    if t - last < COOL or t < W + 20 or t + 2 + max(HOLD) >= N: continue
                    last = t; e = t + 1
                    for h in HOLD:
                        x = e + h
                        if not (np.isfinite(c[e]) and np.isfinite(c[x])): continue
                        hi = np.nanmax(H[k, e + 1:x + 1]); lo = np.nanmin(L[k, e + 1:x + 1])
                        ret = (c[x] / c[e] - 1) * 100; up = (hi / c[e] - 1) * 100; dn = (1 - lo / c[e]) * 100
                        # reversão: após flush COMPRA (adverso = queda), após squeeze VENDE (adverso = alta)
                        rv = ret if side == "flush" else -ret; mae = dn if side == "flush" else up
                        b = btc[t] / btc[t - 14 * 1440] - 1 if t >= 14 * 1440 and np.isfinite(btc[t]) and np.isfinite(btc[t - 14 * 1440]) else 0
                        ev.append((k_s, side, h, t0 + t * M, rv, mae, "subindo" if b > .05 else "caindo" if b < -.05 else "lateral"))
    return ev

def resumir(ev, t0, tmax):
    corte = t0 + (tmax - t0) * 2 / 3; res = []; grupos = {}
    for e in ev: grupos.setdefault((e[0], e[1], e[2]), []).append(e)
    for (k_s, side, h), L in sorted(grupos.items()):
        def st(sel, z):
            x = [e for e in sel]
            if len(x) < 30: return None
            bucket = {}
            for e in x: bucket.setdefault(e[3] // 14400000, []).append(e[4])
            bm = np.array([np.mean(v) for v in bucket.values()]); n_eff = len(bm); g = float(np.mean([e[4] for e in x]))
            ic = z * float(bm.std()) / math.sqrt(max(n_eff, 1)); mae = np.array([e[5] for e in x]); rv = np.array([e[4] for e in x])
            marg = np.where(mae >= LIQ, -100.0, (rv - CUST[0]) * LEV)                # retorno sobre a margem, com liquidação a 10x
            stp = np.where(mae >= STOP, -STOP, rv) - CUST[0]                          # variante com stop de 2% no preço
            rg = {r: (float(np.mean([e[4] for e in x if e[6] == r])) if sum(1 for e in x if e[6] == r) >= 15 else None) for r in ("subindo", "lateral", "caindo")}
            return dict(eventos=len(x), n_independente=n_eff, bruto_pct=g, ic95_pct=float(ic), liquido_pct=[g - c for c in CUST], pct_liquidadas_10x=float((mae >= LIQ).mean() * 100),
                        retorno_margem_10x_pct=float(marg.mean()), com_stop2_liquido_pct=float(stp.mean()), por_regime_btc=rg, continuacao_bruto_pct=-g)
        a = st([e for e in L if e[3] < corte], 3.0); b = st([e for e in L if e[3] >= corte], 1.96)
        if a and b: res.append(dict(limiar_sigma=k_s, tipo=side, segura_min=h, exploracao=a, holdout=b, achou=a["liquido_pct"][0] - a["ic95_pct"] > 0, confirmou=b["liquido_pct"][0] - b["ic95_pct"] > 0))
    return sorted(res, key=lambda r: -r["holdout"]["liquido_pct"][0])

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(9); nc = len(SYMS); N = 1440 * 200; c = 100 * np.exp(np.cumsum(rs.standard_t(3, (nc, N)) * 0.0006, axis=1)).astype(np.float32)
        rr = np.zeros_like(c); rr[:, 1:] = np.abs(c[:, 1:] / c[:, :-1] - 1)
        A = {"C": c, "H": c * 1.0004, "L": c * .9996, "V": (rs.exponential(1e5, (nc, N)) * (1 + 400 * rr / 0.0006)).astype(np.float32)}
        ev = eventos(0, A); r = resumir(ev, 0, N * M); print(len(ev), [(x["tipo"], x["limiar_sigma"], x["segura_min"], x["holdout"]["eventos"], round(x["holdout"]["bruto_pct"], 3), x["confirmou"]) for x in r[:5]]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12); ini = (fim[0] - 2, fim[1]) if fim[1] > 1 else (fim[0] - 3, 12)
    t0, A = carregar(ini, fim); N = A["C"].shape[1]; print("moedas:", int(np.isfinite(A["C"]).any(axis=1).sum()), flush=True)
    ev = eventos(t0, A); print("eventos:", len(ev), flush=True); r = resumir(ev, t0, t0 + N * M)
    res = dict(versao="cascata v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), custos_pct=CUST, alavancagem=LEV, liquida_a_pct=LIQ, resultados=r,
               aviso="proxy por velas de 1 min (não usa o feed de liquidações); 30 moedas atuais; exploração=2/3 (z=3,0), holdout=1/3 (z=1,96); erro por buckets de 4h; entrada 1 min após o sinal; 18 combinações")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/cascata_2anos.json", "w"), indent=1)
    for x in r: print(x["tipo"], "sigma", x["limiar_sigma"], "segura", x["segura_min"], "n(hold)", x["holdout"]["eventos"], "neff", x["holdout"]["n_independente"], "expl", round(x["exploracao"]["bruto_pct"], 3), "hold", round(x["holdout"]["bruto_pct"], 3), "liq.10", round(x["holdout"]["liquido_pct"][0], 3), "±", round(x["holdout"]["ic95_pct"], 3), "liquidadas10x%", round(x["holdout"]["pct_liquidadas_10x"], 1), "margem10x%", round(x["holdout"]["retorno_margem_10x_pct"], 2), "stop2", round(x["holdout"]["com_stop2_liquido_pct"], 3), "achou", x["achou"], "conf", x["confirmou"])
