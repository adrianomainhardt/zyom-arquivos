# Laboratório de 3 anos: estratégias "mercado neutro" (compra e vende ao mesmo tempo, não depende do BTC subir ou cair).
# Método: descobrir nos 2 primeiros anos (exploração) e CONFIRMAR no último ano (holdout), sem ajustar nada depois de ver o holdout.
import io, json, math, sys, zipfile, os, datetime as dt, urllib.request, urllib.error, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "confirmacao3anos"))
import confirmacao as base
warnings.filterwarnings("ignore")
H4 = 14400000
FURL = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{y}-{m:02d}.zip"
CUSTOS = [0.08, 0.16, 0.24]; DIA = 86400000

def baixar_f(a):
    s, y, m = a
    try:
        with urllib.request.urlopen(FURL.format(s=s, y=y, m=m), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        out = []
        for ln in z.read(z.namelist()[0]).decode().splitlines():
            p = ln.split(",")
            if p[0].isdigit(): out.append((round(int(p[0]) / H4) * H4, float(p[2])))
        return s, out
    except Exception:
        return s, []

def carregar_f(ini, fim):
    F = {}
    with ThreadPoolExecutor(12) as ex:
        for s, o in ex.map(baixar_f, [(s, y, m) for s in base.SYMS for y, m in base.meses(ini, fim)]):
            F.setdefault(s, {}).update(dict(o))
    return F

def rodar(S, F, D):
    syms = list(S.keys()); T = np.array(sorted(S["BTCUSDT"].keys()), dtype=np.int64); nT = len(T)
    pos = {t: i for i, t in enumerate(T)}
    C = np.full((len(syms), nT), np.nan); FM = np.zeros((len(syms), nT)); FM_nan = np.full((len(syms), nT), np.nan)
    for k, s in enumerate(syms):
        for t, c in S[s].items():
            i = pos.get(t)
            if i is not None: C[k, i] = c
        for t, r in F.get(s, {}).items():
            i = pos.get(t)
            if i is not None: FM[k, i] = r; FM_nan[k, i] = r
    cumF = np.cumsum(FM, axis=1)
    btc = C[syms.index("BTCUSDT")]; tEnd = T[-1]; t0 = tEnd - D * DIA
    tem_fund = np.isfinite(FM_nan).sum() > 1000
    LBS = {"REV1d": (6, -1), "REV3d": (18, -1), "REV7d": (42, -1), "MOM14d": (84, 1)}
    HOLDS = {"REV1d": [2, 6], "REV3d": [2, 6], "REV7d": [2, 6], "MOM14d": [6, 18], "FUND": [6, 18]}
    acc = {}
    for ti in range(100, nT):
        t = T[ti]
        if t < t0: continue
        b14 = btc[ti] / btc[ti - 84] - 1; reg = "subindo" if b14 > .05 else "caindo" if b14 < -.05 else "lateral"
        sig = {}
        for nm, (L, sg) in LBS.items(): sig[nm] = sg * (C[:, ti] / C[:, ti - L] - 1)
        if tem_fund:
            w = FM_nan[:, ti - 5:ti + 1]; sig["FUND"] = -np.nanmean(w, axis=1)
        for nm, s in sig.items():
            ok = np.where(np.isfinite(s) & np.isfinite(C[:, ti]))[0]
            if len(ok) < 20: continue
            o = ok[np.argsort(s[ok])]; q = min(8, int(len(ok) * .2)); short, lng = o[:q], o[-q:]
            for h in HOLDS[nm]:
                if ti + h >= nT: continue
                f = C[:, ti + h] / C[:, ti] - 1
                a, b = f[lng], f[short]
                if not (np.isfinite(a).all() and np.isfinite(b).all()): continue
                fs = (cumF[:, ti + h] - cumF[:, ti + 1]) * 100           # funding pago entre entrada e saída
                fund = (fs[short].mean() - fs[lng].mean()) / 2 if tem_fund else 0.0
                preco = (a.mean() - b.mean()) / 2 * 100
                acc.setdefault((nm, h), []).append((t, reg, preco + fund, preco, fund))
    ini, fim = t0, tEnd; corte = t0 + (tEnd - t0) * 2 / 3
    def st(lst, h, z):
        if len(lst) < h * 5: return None
        g = np.array([x[2] for x in lst]); neff = max(len(g) / h, 1); ic = z * g.std() / math.sqrt(neff)
        rg = {}
        for n in ("subindo", "lateral", "caindo"):
            x = [y[2] for y in lst if y[1] == n]; rg[n] = {"n": round(len(x) / h), "media_pct": float(np.mean(x))} if x else None
        return dict(n_independente=round(neff), bruto_pct=float(g.mean()), ic95_pct=float(ic), preco_pct=float(np.mean([x[3] for x in lst])),
                    funding_pct=float(np.mean([x[4] for x in lst])), liquido_pct=[float(g.mean() - c) for c in CUSTOS], por_regime_btc=rg)
    out = []
    for (nm, h), lst in acc.items():
        ex = [x for x in lst if x[0] < corte]; ho = [x for x in lst if x[0] >= corte]
        e = st(ex, h, 3.0); o = st(ho, h, 1.96)
        if not e or not o: continue
        achou = e["liquido_pct"][1] - e["ic95_pct"] > 0                     # na exploração: líquido (custo 0,16) acima da margem de erro
        conf = o["liquido_pct"][1] - o["ic95_pct"] > 0                       # no holdout: idem
        reg_ok = all(v and v["media_pct"] > 0 for v in o["por_regime_btc"].values())
        out.append(dict(estrategia=nm, segura_h=h * 4, exploracao=e, holdout=o, achou_na_exploracao=achou, confirmou_no_holdout=conf,
                        positivo_em_todos_os_regimes_holdout=reg_ok))
    return dict(resultados=sorted(out, key=lambda r: -r["holdout"]["liquido_pct"][1]), tem_funding=bool(tem_fund),
                periodo=dict(ini=dt.datetime.fromtimestamp(ini / 1000, dt.UTC).isoformat(), corte=dt.datetime.fromtimestamp(corte / 1000, dt.UTC).isoformat(), fim=dt.datetime.fromtimestamp(tEnd / 1000, dt.UTC).isoformat()),
                moedas=len(syms))

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(2); n = 6 * 500; T0 = 1_700_000_000_000 // H4 * H4
        S = {s: {T0 + i * H4: float(v) for i, v in enumerate(100 * np.exp(np.cumsum(rs.normal(0, .01, n))))} for s in ["BTCUSDT"] + base.SYMS[1:40]}
        F = {s: {T0 + i * H4: float(rs.normal(0.0001, 0.0002)) for i in range(0, n, 2)} for s in S}
        r = rodar(S, F, 400); print(r["tem_funding"], [(x["estrategia"], x["segura_h"], round(x["holdout"]["bruto_pct"], 3), x["confirmou_no_holdout"]) for x in r["resultados"]]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    S = base.carregar(ini, fim); F = carregar_f(ini, fim); print("moedas", len(S), "com funding", sum(1 for v in F.values() if v))
    res = rodar(S, F, 1095); res.update(versao="lab 3 anos v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), custos_pct=CUSTOS,
        aviso="lista de moedas fixa e atual (viés de sobrevivência); exploração=2 primeiros anos, holdout=último ano; margens z=3,0 (exploração) e 1,96 (holdout)")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/lab_3anos.json", "w"), indent=1)
    for r in res["resultados"]: print(r["estrategia"], r["segura_h"], "expl", round(r["exploracao"]["bruto_pct"], 3), "hold", round(r["holdout"]["bruto_pct"], 3), "liq.16", round(r["holdout"]["liquido_pct"][1], 3), "±", round(r["holdout"]["ic95_pct"], 3), "achou", r["achou_na_exploracao"], "conf", r["confirmou_no_holdout"])
