# Teste de confirmação com ~3 anos: mesma regra fixada antes (momentum cross-section em velas de 4h).
# Dados: arquivos mensais públicos da Binance (data.binance.vision). Sem chave, sem custo.
import io, json, math, sys, zipfile, datetime as dt, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/4h/{s}-4h-{y}-{m:02d}.zip"
SYMS = ("BTC ETH BNB SOL XRP DOGE ADA TRX AVAX LINK DOT LTC BCH ATOM UNI ETC XLM NEAR FIL APT ARB OP INJ SUI "
        "AAVE MKR RUNE FTM SAND MANA AXS GALA CHZ EOS XTZ ALGO VET THETA GRT SNX CRV LDO IMX STX HBAR "
        "ICP EGLD FLOW KAVA ZEC DASH XMR COMP 1INCH ENJ ZIL BAT ONE IOTA NEO").split()
SYMS = [s + "USDT" for s in SYMS]
LBS, HOLDS, PRIM = [10, 14, 21, 30], [2, 6, 18], (14, 6)
CUSTOS = [0.08, 0.16, 0.24]
DIA = 86400000

def meses(ini, fim):
    y, m = ini
    while (y, m) <= fim:
        yield y, m
        m += 1
        if m > 12: y, m = y + 1, 1

def baixar(args):
    s, y, m = args
    try:
        with urllib.request.urlopen(BASE.format(s=s, y=y, m=m), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        out = []
        for ln in z.read(z.namelist()[0]).decode().splitlines():
            p = ln.split(",")
            if not p[0].isdigit(): continue
            t = int(p[0]); t = t // 1000 if t > 10**14 else t
            out.append((t, float(p[4])))
        return s, out
    except urllib.error.HTTPError:
        return s, []
    except Exception as e:
        print("falha", s, y, m, e, file=sys.stderr); return s, []

def carregar(ini, fim):
    tarefas = [(s, y, m) for s in SYMS for y, m in meses(ini, fim)]
    S = {}
    with ThreadPoolExecutor(12) as ex:
        for s, o in ex.map(baixar, tarefas):
            S.setdefault(s, []).extend(o)
    return {s: dict(sorted(dict(v).items())) for s, v in S.items() if len(v) > 200}

def calcular(S, D):
    T = np.array(sorted(S["BTCUSDT"].keys()), dtype=np.int64)
    pos = {t: i for i, t in enumerate(T)}
    syms = list(S.keys()); C = np.full((len(syms), len(T)), np.nan)
    for k, s in enumerate(syms):
        for t, c in S[s].items():
            i = pos.get(t)
            if i is not None: C[k, i] = c
    btc = C[syms.index("BTCUSDT")]
    nT = len(T); tEnd = T[-1]; t0 = tEnd - D * DIA
    rng = np.random.default_rng(20261201)
    acc, plac = {}, []
    for ti in range(max(LBS) * 6, nT):
        t = T[ti]
        if t < t0: continue
        b14 = btc[ti] / btc[ti - 84] - 1
        reg = "subindo" if b14 > .05 else "caindo" if b14 < -.05 else "lateral"
        for lb in LBS:
            L = lb * 6
            with np.errstate(all="ignore"):
                r = C[:, ti] / C[:, ti - L] - 1
            ok = np.where(np.isfinite(r))[0]
            if len(ok) < 20: continue
            ordem = ok[np.argsort(r[ok])]
            q = min(8, int(len(ok) * 0.2)); lose, win = ordem[:q], ordem[-q:]
            for h in HOLDS:
                if ti + h >= nT: continue
                f = C[:, ti + h] / C[:, ti] - 1
                a, b = f[win], f[lose]
                if not (np.isfinite(a).all() and np.isfinite(b).all()): continue
                acc.setdefault((lb, h), []).append((t, reg, (a.mean() - b.mean()) / 2 * 100))
                if (lb, h) == PRIM:
                    sh = rng.permutation(ok); pa, pb = f[sh[:q]], f[sh[q:2 * q]]
                    if np.isfinite(pa).all() and np.isfinite(pb).all():
                        plac.append((pa.mean() - pb.mean()) / 2 * 100)
    cortes = [t0 + (tEnd - t0) / 3, t0 + 2 * (tEnd - t0) / 3]
    def stats(lst, h, z):
        g = np.array([x[2] for x in lst]); n = len(g); neff = max(n / h, 1)
        m = g.mean(); sd = g.std(); ic = z * sd / math.sqrt(neff)
        tm = np.array([x[0] for x in lst])
        terc = [float(g[sel].mean()) if sel.any() else None for sel in
                (tm < cortes[0], (tm >= cortes[0]) & (tm < cortes[1]), tm >= cortes[1])]
        rg = {}
        for nm in ("subindo", "lateral", "caindo"):
            x = [y[2] for y in lst if y[1] == nm]
            rg[nm] = {"n": round(len(x) / h), "media_bruta_pct": float(np.mean(x))} if x else None
        return dict(n=n, neff=round(neff), bruto=float(m), ic=float(ic), terc=terc, reg=rg)
    def vered(s, c):
        net = s["bruto"] - c; tn = [None if x is None else x - c for x in s["terc"]]
        if s["neff"] < 30: return "Poucos dados"
        if net - s["ic"] > 0 and all(x is not None and x > 0 for x in tn): return "Vantagem provável"
        if net + s["ic"] < 0: return "Sem vantagem (perde)"
        return "Inconclusivo"
    grade = []
    for (lb, h), lst in acc.items():
        prim = (lb, h) == PRIM; s = stats(lst, h, 1.96 if prim else 2.64)
        grade.append(dict(janela_dias=lb, segura_h=h * 4, primaria=prim, n_independente=s["neff"],
            bruto_pct=s["bruto"], ic95_pct=s["ic"], liquido_pct=[s["bruto"] - c for c in CUSTOS],
            tercos_bruto_pct=s["terc"], por_regime_btc=s["reg"],
            veredito_so_taxa=vered(s, .08), veredito_deslizamento_leve=vered(s, .16)))
    p = np.array(plac)
    pl = dict(n=len(p), bruto_pct=float(p.mean()), ic95_pct=float(1.96 * p.std() / math.sqrt(max(len(p) / PRIM[1], 1)))) if len(p) else None
    ch = float((btc[np.isfinite(btc)][-1] / btc[np.isfinite(btc)][max(0, len(btc) - D * 6)] - 1) * 100)
    return dict(grade=grade, placebo=pl, btc_variacao_periodo_pct=ch, moedas=len(syms),
                periodo=dict(ini=dt.datetime.utcfromtimestamp(t0 / 1000).isoformat(), fim=dt.datetime.utcfromtimestamp(tEnd / 1000).isoformat()))

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:   # dados sintéticos (passeio aleatório): não deve achar vantagem
        rs = np.random.default_rng(1); n = 6 * 400; T0 = 1_700_000_000_000
        S = {s: {T0 + i * 14400000: float(v) for i, v in enumerate(100 * np.exp(np.cumsum(rs.normal(0, .01, n))))} for s in ["BTCUSDT"] + SYMS[1:40]}
        r = calcular(S, 300); print(json.dumps({k: r[k] for k in ("placebo", "moedas")}))
        print([ (g["janela_dias"], g["segura_h"], round(g["bruto_pct"], 3), g["veredito_so_taxa"]) for g in r["grade"] if g["primaria"]]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    S = carregar(ini, fim); print("moedas com dados:", len(S))
    res = calcular(S, 1095)
    res.update(versao="confirmacao 3 anos v1", gerado_em=dt.datetime.utcnow().isoformat(), regra_primaria=dict(janela_dias=14, segura_h=24, longs=8, shorts=8),
               custos_pct=CUSTOS, aviso="lista de moedas fixa e atual: favorece um pouco (viés de sobrevivência)")
    import os; os.makedirs("resultados", exist_ok=True)
    json.dump(res, open("resultados/confirmacao_3anos.json", "w"), indent=1)
    P = next(g for g in res["grade"] if g["primaria"]); print(json.dumps(P, indent=1)); print("placebo", res["placebo"])
