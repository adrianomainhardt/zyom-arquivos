# Modelo que junta TUDO (velas, fluxo de compra/venda, funding, interesse aberto, long/short, volume) e escolhe a melhor opção.
# Validação "walk-forward": a cada mês, treina só com os 12 meses anteriores e prevê o mês seguinte, que ele nunca viu.
import io, json, math, sys, zipfile, os, datetime as dt, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
warnings.filterwarnings("ignore")
D0 = os.path.dirname(os.path.abspath(__file__))
for p in ("confirmacao3anos", "laboratorio3anos", "posicionamento3anos"): sys.path.insert(0, os.path.join(D0, "..", p))
import confirmacao as base
import lab, pos
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
H4 = 14400000; HOLD = 6; Q = 6; CUSTOS = [0.08, 0.16, 0.24]; NCOINS = 30

def baixar_k(a):
    s, y, m = a
    try:
        with urllib.request.urlopen(base.BASE.format(s=s, y=y, m=m), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        out = []
        for ln in z.read(z.namelist()[0]).decode().splitlines():
            p = ln.split(",")
            if p[0].isdigit():
                t = int(p[0]); t = t // 1000 if t > 10**14 else t
                out.append((t, (float(p[4]), float(p[7]), float(p[10]))))
        return s, out
    except Exception: return s, []

def carregar_k(syms, ini, fim):
    S = {}
    with ThreadPoolExecutor(12) as ex:
        for s, o in ex.map(baixar_k, [(s, y, m) for s in syms for y, m in base.meses(ini, fim)]): S.setdefault(s, {}).update(dict(o))
    return {s: v for s, v in S.items() if len(v) > 300}

def rs_(X, L, cs=None):
    cs = np.cumsum(np.nan_to_num(X), axis=1); o = np.full(X.shape, np.nan); o[:, L:] = cs[:, L:] - cs[:, :-L]; return o
def retorno(C, L): o = np.full(C.shape, np.nan); o[:, L:] = C[:, L:] / C[:, :-L] - 1; return o
def media_janela(X, L):
    st = np.stack([np.concatenate([np.full((X.shape[0], k), np.nan), X[:, :X.shape[1] - k]], axis=1) for k in range(L)]); return np.nanmean(st, axis=0)
def rank_norm(X):
    fin = np.isfinite(X); r = np.argsort(np.argsort(np.where(fin, X, np.inf), axis=0), axis=0).astype(float); cnt = fin.sum(axis=0)
    o = r / np.maximum(cnt - 1, 1) - 0.5; o[~fin] = 0; o[:, cnt < 15] = 0; return o

def construir(S, F, M):
    syms = list(S.keys()); T = np.array(sorted(S["BTCUSDT"].keys()), dtype=np.int64); nT = len(T); pos_ = {t: i for i, t in enumerate(T)}; n = len(syms)
    C, QV, TB, FMn, OI, TOP, CR, TK = (np.full((n, nT), np.nan) for _ in range(8))
    for k, s in enumerate(syms):
        for t, (c, q, b) in S[s].items():
            i = pos_.get(t)
            if i is not None: C[k, i], QV[k, i], TB[k, i] = c, q, b
        for t, r in F.get(s, {}).items():
            i = pos_.get(t)
            if i is not None: FMn[k, i] = r
        for t, v in M.get(s, {}).items():
            i = pos_.get(t)
            if i is not None: OI[k, i], TOP[k, i], CR[k, i], TK[k, i] = v
    r4 = retorno(C, 1); btc = C[syms.index("BTCUSDT")]; feats = {}
    for nm, L in (("ret1d", 6), ("ret3d", 18), ("ret7d", 42), ("ret14d", 84), ("ret30d", 180)): feats[nm] = retorno(C, L)
    feats["ret4h"] = r4
    for L, nm in ((6, "1d"), (42, "7d")): feats["rel_btc_" + nm] = retorno(C, L) - retorno(btc[None, :], L)
    s1, s2 = rs_(r4, 42), rs_(np.nan_to_num(r4) ** 2, 42); feats["vol7d"] = np.sqrt(np.maximum(s2 / 42 - (s1 / 42) ** 2, 0))
    for L, nm in ((6, "1d"), (42, "7d")):
        with np.errstate(all="ignore"): feats["fluxo_" + nm] = rs_(2 * TB - QV, L) / rs_(QV, L)
    with np.errstate(all="ignore"): feats["vol_rel"] = rs_(QV, 6) / (rs_(QV, 42) / 7)
    feats["funding"] = media_janela(FMn, 6)
    with np.errstate(all="ignore"):
        for L, nm in ((6, "1d"), (42, "7d")):
            o = np.full(OI.shape, np.nan); o[:, L:] = OI[:, L:] / OI[:, :-L] - 1; feats["oi_" + nm] = o
        feats["multidao"] = media_janela(np.log(CR), 6); feats["grandes_vs_multidao"] = media_janela(np.log(TOP) - np.log(CR), 6)
    feats["fluxo_taker"] = media_janela(TK, 6)
    with np.errstate(all="ignore"):
        y = np.full(C.shape, np.nan); y[:, :-HOLD] = C[:, HOLD:] / C[:, :-HOLD] - 1
    FMz = np.nan_to_num(FMn); cumF = np.cumsum(FMz, axis=1)
    names = list(feats.keys()); X = np.stack([rank_norm(feats[k]) for k in names])
    return syms, T, C, y, X, names, cumF, btc

def avaliar(syms, T, C, y, X, names, cumF, btc):
    nf, n, nT = X.shape; ym = np.array([(dt.datetime.fromtimestamp(t / 1000, dt.UTC).year * 12 + dt.datetime.fromtimestamp(t / 1000, dt.UTC).month) for t in T])
    ok_y = np.isfinite(y); yr = rank_norm(np.where(ok_y, y, np.nan))       # alvo: posição relativa do retorno futuro (24h) entre as moedas
    nval = (np.isfinite(C) & ok_y).sum(axis=0); good = nval >= 20
    meses = sorted(set(ym)); res = {k: [] for k in ("ridge", "hgb", "conjunto", "placebo")}; rng = np.random.default_rng(20261201); coefs = []
    for mi in meses[12:]:
        te = np.where((ym == mi) & good & (np.arange(nT) % HOLD == 0) & (np.arange(nT) + HOLD + 1 < nT))[0]
        t_first = np.where(ym == mi)[0][0]; tr = np.where((ym >= mi - 12) & (ym < mi) & (np.arange(nT) <= t_first - HOLD - 1) & good)[0]
        if len(te) < 5 or len(tr) < 500: continue
        rows = lambda ts: [(k, t) for t in ts for k in range(n) if np.isfinite(C[k, t]) and ok_y[k, t]] if False else None
        mask = np.isfinite(C) & ok_y
        ktr, ttr = np.where(mask[:, tr]); ttr = tr[ttr]; Xtr = X[:, ktr, ttr].T; ytr = yr[ktr, ttr]
        m1 = Ridge(alpha=200.0).fit(Xtr, ytr); m2 = HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=2.0, random_state=1).fit(Xtr, ytr)
        coefs.append(m1.coef_)
        for t in te:
            v = np.where(np.isfinite(C[:, t]) & np.isfinite(C[:, t + HOLD]))[0]
            if len(v) < 20: continue
            Xt = X[:, v, t].T; p1, p2 = m1.predict(Xt), m2.predict(Xt)
            pr = {"ridge": p1, "hgb": p2, "conjunto": np.argsort(np.argsort(p1)) + np.argsort(np.argsort(p2)), "placebo": rng.random(len(v))}
            f = C[v, t + HOLD] / C[v, t] - 1; fs = (cumF[v, t + HOLD] - cumF[v, t + 1]) * 100
            b14 = btc[t] / btc[t - 84] - 1 if t >= 84 else 0; reg = "subindo" if b14 > .05 else "caindo" if b14 < -.05 else "lateral"
            for nm, p in pr.items():
                o = np.argsort(p); sh, lg = o[:Q], o[-Q:]
                g = (f[lg].mean() - f[sh].mean()) / 2 * 100 + (fs[sh].mean() - fs[lg].mean()) / 2
                res[nm].append((t, reg, g, mi))
    out = {}
    for nm, L in res.items():
        if not L: continue
        g = np.array([x[2] for x in L]); n_ = len(g); ic = 2.4 * g.std() / math.sqrt(n_)
        mm = {}
        for x in L: mm.setdefault(x[3], []).append(x[2])
        mens = [float(np.mean(v)) for k, v in sorted(mm.items())]
        rg = {}
        for r in ("subindo", "lateral", "caindo"):
            z = [x[2] for x in L if x[1] == r]; rg[r] = {"n": len(z), "media_pct": float(np.mean(z))} if z else None
        liq = [float(g.mean() - c) for c in CUSTOS]
        out[nm] = dict(n_dias=n_, bruto_pct=float(g.mean()), ic_pct=float(ic), liquido_pct=liq, meses_positivos_pct=float(np.mean([m > 0 for m in mens]) * 100), meses=len(mens),
                       por_regime_btc=rg, confirmou=bool(liq[1] - ic > 0 and np.mean([m - 0.16 > 0 for m in mens]) >= 0.6))
    imp = sorted(zip(names, np.mean(coefs, axis=0).tolist()), key=lambda x: -abs(x[1])) if coefs else []
    return out, imp

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(11); n = 6 * 900; T0 = 1_640_995_200_000; ss = ["BTCUSDT"] + base.SYMS[1:30]
        S = {s: {T0 + i * H4: (float(v), float(q), float(q * rs.uniform(.4, .6))) for i, (v, q) in enumerate(zip(100 * np.exp(np.cumsum(rs.normal(0, .01, n))), rs.uniform(1e6, 2e6, n)))} for s in ss}
        F = {s: {T0 + i * H4: float(rs.normal(1e-4, 2e-4)) for i in range(0, n, 2)} for s in ss}
        Mm = {s: {T0 + i * H4: (float(rs.uniform(1e6, 2e6)), float(rs.uniform(.5, 2)), float(rs.uniform(.5, 2)), float(rs.uniform(.5, 2))) for i in range(n)} for s in ss}
        o, imp = avaliar(*construir(S, F, Mm)); print({k: (round(v["bruto_pct"], 3), v["meses"], v["confirmou"]) for k, v in o.items()}); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    base.SYMS = base.SYMS[:NCOINS]; syms = base.SYMS
    S = carregar_k(syms, ini, fim); F = lab.carregar_f(ini, fim)
    d_ini = dt.date(ini[0], ini[1], 1); d_fim = dt.date(fim[0] + (fim[1] == 12), fim[1] % 12 + 1, 1) - dt.timedelta(days=1)
    Mm = pos.carregar_m(list(S.keys()), d_ini, d_fim); print("moedas", len(S), "com metricas", sum(1 for v in Mm.values() if v), flush=True)
    out, imp = avaliar(*construir(S, F, Mm))
    res = dict(versao="modelo walk-forward v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), custos_pct=CUSTOS, resultados=out, pesos_ridge=imp,
               aviso="30 moedas grandes atuais (viés de sobrevivência); treino 12 meses móveis, previsão do mês seguinte; rebalanceio diário 6 compras/6 vendas; z=2,4; confirma se líquido(0,16%)-margem>0 e >=60% dos meses acima do custo")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/modelo_3anos.json", "w"), indent=1)
    for k, v in out.items(): print(k, "dias", v["n_dias"], "bruto", round(v["bruto_pct"], 3), "±", round(v["ic_pct"], 3), "liq", [round(x, 3) for x in v["liquido_pct"]], "meses+", round(v["meses_positivos_pct"]), "regimes", {r: (round(z["media_pct"], 3) if z else None) for r, z in v["por_regime_btc"].items()}, "CONFIRMOU" if v["confirmou"] else "nao")
    print("pesos:", [(a, round(b, 4)) for a, b in imp[:8]])
