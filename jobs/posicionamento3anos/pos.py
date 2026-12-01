# Posicionamento do mercado (interesse aberto, compradores/vendedores agressivos, long/short de grandes traders e da multidão) + funding.
# Mesmo método: exploração (2 primeiros anos) e holdout (último ano). Mercado neutro: compra e vende ao mesmo tempo.
import io, json, math, sys, zipfile, os, datetime as dt, urllib.request, urllib.error, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
D0 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(D0, "..", "confirmacao3anos")); sys.path.insert(0, os.path.join(D0, "..", "laboratorio3anos"))
import confirmacao as base
import lab
warnings.filterwarnings("ignore")
H4 = 14400000; DIA = 86400000; CUSTOS = [0.08, 0.16, 0.24]
MURL = "https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip"
NCOINS = 30
ERRO = []

def baixar_m(a):
    s, d = a
    for tent in range(2):
        try:
            with urllib.request.urlopen(MURL.format(s=s, d=d), timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            linhas = z.read(z.namelist()[0]).decode().splitlines()
            h = linhas[0].split(","); ix = {n: i for i, n in enumerate(h)}
            base_t = int(dt.datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp() * 1000)
            out = {}
            for ln in linhas[1:]:
                p = ln.split(",")
                hh, mm, ss = p[ix["create_time"]].split(" ")[1].split(":")
                t = base_t + (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 1000
                tc = -(-t // H4) * H4 - H4                      # vela de 4h cujo fechamento é >= t
                try: v = (float(p[ix["sum_open_interest_value"]]), float(p[ix["sum_toptrader_long_short_ratio"]]), float(p[ix["count_long_short_ratio"]]), float(p[ix["sum_taker_long_short_vol_ratio"]]))
                except ValueError: continue
                if tc not in out or t >= out[tc][0]: out[tc] = (t, v)
            return s, {k: v[1] for k, v in out.items()}
        except urllib.error.HTTPError as e:
            if e.code == 404: return s, {}
        except Exception as e:
            if not ERRO: ERRO.append(repr(e)); print("erro de leitura (primeiro):", repr(e), flush=True)
    return s, {}

def carregar_m(syms, d_ini, d_fim):
    dias = []; d = d_ini
    while d <= d_fim: dias.append(d.isoformat()); d += dt.timedelta(days=1)
    M = {s: {} for s in syms}
    with ThreadPoolExecutor(16) as ex:
        for s, o in ex.map(baixar_m, [(s, d) for s in syms for d in dias]): M[s].update(o)
    return M

def rodar(S, F, M, D):
    syms = list(S.keys()); T = np.array(sorted(S["BTCUSDT"].keys()), dtype=np.int64); nT = len(T); pos = {t: i for i, t in enumerate(T)}
    n = len(syms); C = np.full((n, nT), np.nan); FMn = np.full((n, nT), np.nan); FM = np.zeros((n, nT))
    OI, TOP, CR, TK = (np.full((n, nT), np.nan) for _ in range(4))
    for k, s in enumerate(syms):
        for t, c in S[s].items():
            i = pos.get(t)
            if i is not None: C[k, i] = c
        for t, r in F.get(s, {}).items():
            i = pos.get(t)
            if i is not None: FMn[k, i] = r; FM[k, i] = r
        for t, v in M.get(s, {}).items():
            i = pos.get(t)
            if i is not None: OI[k, i], TOP[k, i], CR[k, i], TK[k, i] = v
    cumF = np.cumsum(FM, axis=1); btc = C[syms.index("BTCUSDT")]; tEnd = T[-1]; t0 = tEnd - D * DIA
    lcr, lsm = np.log(CR), np.log(TOP) - np.log(CR)
    rk = lambda x, ok: np.argsort(np.argsort(x[ok])).astype(float)
    HOLDS = [6, 18]; acc = {}
    for ti in range(100, nT):
        t = T[ti]
        if t < t0: continue
        b14 = btc[ti] / btc[ti - 84] - 1; reg = "subindo" if b14 > .05 else "caindo" if b14 < -.05 else "lateral"
        fund = -np.nanmean(FMn[:, ti - 5:ti + 1], axis=1)
        oic = OI[:, ti] / OI[:, ti - 6] - 1; tak = np.nanmean(TK[:, ti - 5:ti + 1], axis=1)
        crowd = -np.nanmean(lcr[:, ti - 5:ti + 1], axis=1); smart = np.nanmean(lsm[:, ti - 5:ti + 1], axis=1)
        sig = {"FUND": fund, "FLUXO_COMPRA": tak, "FLUXO_CONTRA": -tak, "MULTIDAO_CONTRA": crowd, "GRANDES_VS_MULTIDAO": smart, "OI_SOBE": oic, "OI_SOBE_CONTRA": -oic}
        okc = np.isfinite(fund) & np.isfinite(crowd) & np.isfinite(C[:, ti])
        if okc.sum() >= 20:
            o = np.where(okc)[0]; cmb = np.full(n, np.nan); cmb[o] = rk(fund, o) + rk(crowd, o); sig["FUND+MULTIDAO"] = cmb
        for nm, s in sig.items():
            ok = np.where(np.isfinite(s) & np.isfinite(C[:, ti]))[0]
            if len(ok) < 15: continue
            o = ok[np.argsort(s[ok])]; q = min(6, int(len(ok) * .2)); short, lng = o[:q], o[-q:]
            for h in HOLDS:
                if ti + h >= nT: continue
                f = C[:, ti + h] / C[:, ti] - 1; a, b = f[lng], f[short]
                if not (np.isfinite(a).all() and np.isfinite(b).all()): continue
                fs = (cumF[:, ti + h] - cumF[:, ti + 1]) * 100
                fund_p = (fs[short].mean() - fs[lng].mean()) / 2; preco = (a.mean() - b.mean()) / 2 * 100
                acc.setdefault((nm, h), []).append((t, reg, preco + fund_p, preco, fund_p))
    corte = t0 + (tEnd - t0) * 2 / 3
    def st(lst, h, z):
        if len(lst) < h * 5: return None
        g = np.array([x[2] for x in lst]); neff = max(len(g) / h, 1); ic = z * g.std() / math.sqrt(neff); rg = {}
        for nn in ("subindo", "lateral", "caindo"):
            x = [y[2] for y in lst if y[1] == nn]; rg[nn] = {"n": round(len(x) / h), "media_pct": float(np.mean(x))} if x else None
        return dict(n_independente=round(neff), bruto_pct=float(g.mean()), ic95_pct=float(ic), preco_pct=float(np.mean([x[3] for x in lst])), funding_pct=float(np.mean([x[4] for x in lst])),
                    liquido_pct=[float(g.mean() - c) for c in CUSTOS], por_regime_btc=rg)
    out = []
    for (nm, h), lst in acc.items():
        e = st([x for x in lst if x[0] < corte], h, 3.0); o = st([x for x in lst if x[0] >= corte], h, 1.96)
        if not e or not o: continue
        out.append(dict(estrategia=nm, segura_h=h * 4, exploracao=e, holdout=o, achou_na_exploracao=e["liquido_pct"][1] - e["ic95_pct"] > 0,
                        confirmou_no_holdout=o["liquido_pct"][1] - o["ic95_pct"] > 0, positivo_em_todos_os_regimes_holdout=all(v and v["media_pct"] > 0 for v in o["por_regime_btc"].values())))
    cob = {s: len(M.get(s, {})) for s in syms}
    return dict(resultados=sorted(out, key=lambda r: -r["holdout"]["liquido_pct"][1]), moedas=n, cobertura_velas_com_metricas=cob,
                periodo=dict(ini=dt.datetime.fromtimestamp(t0 / 1000, dt.UTC).isoformat(), corte=dt.datetime.fromtimestamp(corte / 1000, dt.UTC).isoformat(), fim=dt.datetime.fromtimestamp(tEnd / 1000, dt.UTC).isoformat()))

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(3); n = 6 * 500; T0 = 1_700_000_000_000 // H4 * H4; ss = ["BTCUSDT"] + base.SYMS[1:30]
        S = {s: {T0 + i * H4: float(v) for i, v in enumerate(100 * np.exp(np.cumsum(rs.normal(0, .01, n))))} for s in ss}
        F = {s: {T0 + i * H4: float(rs.normal(1e-4, 2e-4)) for i in range(0, n, 2)} for s in ss}
        M = {s: {T0 + i * H4: (float(rs.uniform(1e6, 2e6)), float(rs.uniform(.5, 2)), float(rs.uniform(.5, 2)), float(rs.uniform(.5, 2))) for i in range(n)} for s in ss}
        r = rodar(S, F, M, 400); print([(x["estrategia"], x["segura_h"], round(x["holdout"]["bruto_pct"], 3), x["confirmou_no_holdout"]) for x in r["resultados"]]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    base.SYMS = base.SYMS[:NCOINS]
    S = base.carregar(ini, fim); F = lab.carregar_f(ini, fim)
    d_ini = dt.date(ini[0], ini[1], 1); d_fim = dt.date(fim[0] + (fim[1] == 12), fim[1] % 12 + 1, 1) - dt.timedelta(days=1)
    # sonda: confirma o formato do arquivo antes de baixar tudo
    s0, o0 = baixar_m(("BTCUSDT", (d_ini + dt.timedelta(days=40)).isoformat())); print("sonda BTC metricas:", len(o0), "velas", list(o0.items())[:2])
    M = carregar_m(list(S.keys()), d_ini, d_fim); print("moedas", len(S), "com metricas", sum(1 for v in M.values() if v))
    res = rodar(S, F, M, 1095); res.update(versao="posicionamento 3 anos v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), custos_pct=CUSTOS,
        aviso="30 moedas grandes (lista fixa atual, viés de sobrevivência); exploração=2 primeiros anos z=3,0; holdout=último ano z=1,96")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/posicionamento_3anos.json", "w"), indent=1)
    for r in res["resultados"]: print(r["estrategia"], r["segura_h"], "expl", round(r["exploracao"]["bruto_pct"], 3), "hold", round(r["holdout"]["bruto_pct"], 3), "liq.16", round(r["holdout"]["liquido_pct"][1], 3), "±", round(r["holdout"]["ic95_pct"], 3), "achou", r["achou_na_exploracao"], "conf", r["confirmou_no_holdout"])
