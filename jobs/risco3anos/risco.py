# Risco de liquidação em 3 anos: para cada alavancagem, em quantas entradas (long e short, em qualquer momento) o preço teria ido
# contra a posição o suficiente para liquidar dentro de 3, 7, 14 e 30 dias. Usa máxima/mínima de cada vela de 4h (pior caso dentro da vela).
import io, json, sys, zipfile, os, datetime as dt, urllib.request, urllib.error, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
warnings.filterwarnings("ignore")
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D0, "..", "confirmacao3anos"))
import confirmacao as base
H4 = 14400000; JAN = {"3 dias": 18, "7 dias": 42, "14 dias": 84, "30 dias": 180}; LEVS = [2, 3, 4, 5, 6, 8, 10]
GRANDES = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
MANT = 0.5   # margem de manutenção aproximada (%), como no app: distância de liquidação ≈ 100/alav − 0,5

def baixar(a):
    s, y, m = a
    try:
        with urllib.request.urlopen(base.BASE.format(s=s, y=y, m=m), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        out = []
        for ln in z.read(z.namelist()[0]).decode().splitlines():
            p = ln.split(",")
            if p[0].isdigit():
                t = int(p[0]); t = t // 1000 if t > 10**14 else t
                out.append((t, float(p[2]), float(p[3]), float(p[4])))
        return s, out
    except Exception: return s, []

def carregar(ini, fim):
    S = {}
    with ThreadPoolExecutor(12) as ex:
        for s, o in ex.map(baixar, [(s, y, m) for s in base.SYMS for y, m in base.meses(ini, fim)]): S.setdefault(s, []).extend(o)
    return {s: sorted(set(v)) for s, v in S.items() if len(v) > 300}

def analisar(S):
    liq = {lv: 100 / lv - MANT for lv in LEVS}
    acc = {}            # (grupo, direcao, janela) -> lista de MAE%
    pior = []           # piores eventos
    recup = {}          # recuperação depois de ficar X% contra
    for s, rows in S.items():
        a = np.array(rows); t, Hh, Ll, Cc = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        grupo = "grandes" if s in GRANDES else "outras"
        for jn, W in JAN.items():
            if len(Cc) < W + 50: continue
            mxH = swv(Hh[1:], W).max(axis=1)[:len(Cc) - W - 1] if False else swv(Hh[1:], W).max(axis=1)
            mnL = swv(Ll[1:], W).min(axis=1)
            n = min(len(mxH), len(mnL), len(Cc) - 1)
            c0 = Cc[:n]; short = (mxH[:n] / c0 - 1) * 100; lng = (1 - mnL[:n] / c0) * 100
            for d, arr in (("short", short), ("long", lng)):
                acc.setdefault((grupo, d, jn), []).append(arr); acc.setdefault(("todas", d, jn), []).append(arr)
            if jn == "7 dias":
                for d, arr in (("short", short), ("long", lng)):
                    for k in np.argsort(arr)[-3:]: pior.append((float(arr[k]), s, d, dt.datetime.fromtimestamp(t[k] / 1000, dt.UTC).strftime("%Y-%m-%d")))
        W = 180                                     # recuperação em 30 dias dado que ficou X% contra nos primeiros 7 dias
        if len(Cc) > W + 60:
            n = len(Cc) - W - 1; c0 = Cc[:n]; fin = Cc[W:W + n]
            m7s = (swv(Hh[1:], 42).max(axis=1)[:n] / c0 - 1) * 100; m7l = (1 - swv(Ll[1:], 42).min(axis=1)[:n] / c0) * 100
            for d, m7, ret in (("short", m7s, -(fin / c0 - 1) * 100), ("long", m7l, (fin / c0 - 1) * 100)):
                for X in (5, 10, 20):
                    sel = m7 >= X
                    if sel.sum(): recup.setdefault((d, X), []).append((int(sel.sum()), int((ret[sel] > 0).sum()), float(np.mean(ret[sel]))))
    res = []
    for (g, d, jn), L in sorted(acc.items()):
        v = np.concatenate(L); r = dict(grupo=g, direcao=d, janela=jn, entradas=int(len(v)), mae_pct={q: float(np.percentile(v, q)) for q in (50, 90, 99, 99.9)}, mae_max_pct=float(v.max()))
        r["liquidadas_pct"] = {f"{lv}x": float((v >= liq[lv]).mean() * 100) for lv in LEVS}; res.append(r)
    rec = []
    for (d, X), L in sorted(recup.items()):
        n = sum(x[0] for x in L); ok = sum(x[1] for x in L); rec.append(dict(direcao=d, ficou_contra_pct=X, entradas=n, terminou_30d_no_lucro_pct=ok / n * 100, retorno_medio_30d_pct=sum(x[0] * x[2] for x in L) / n))
    return dict(liquidacao=res, recuperacao=rec, piores_7d=[dict(mae_pct=p[0], moeda=p[1], direcao=p[2], data=p[3]) for p in sorted(pior, reverse=True)[:15]],
                distancia_liquidacao_pct={f"{lv}x": liq[lv] for lv in LEVS}, moedas=len(S))

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(5); n = 6 * 500; T0 = 1_700_000_000_000
        S = {}
        for s in ["BTCUSDT", "ETHUSDT", "AAAUSDT"]:
            c = 100 * np.exp(np.cumsum(rs.normal(0, .01, n))); S[s] = [(T0 + i * H4, float(c[i] * 1.004), float(c[i] * .996), float(c[i])) for i in range(n)]
        r = analisar(S); print([(x["grupo"], x["direcao"], x["janela"], x["liquidadas_pct"]["10x"]) for x in r["liquidacao"] if x["grupo"] == "todas"][:4]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12)
    ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    S = carregar(ini, fim); res = analisar(S); res.update(versao="risco 3 anos v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(),
        aviso="usa preço de negociação (não preço de marca); margem de manutenção aproximada 0,5%; entradas em qualquer vela (sem filtro do app); moedas atuais")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/risco_3anos.json", "w"), indent=1)
    for r in res["liquidacao"]:
        if r["grupo"] == "todas": print(r["direcao"], r["janela"], "MAE p50/90/99/99.9/max", [round(r["mae_pct"][q], 1) for q in (50, 90, 99, 99.9)], round(r["mae_max_pct"], 1), "liq%", {k: round(v, 2) for k, v in r["liquidadas_pct"].items()})
    for r in res["recuperacao"]: print(r)
    for r in res["piores_7d"][:10]: print(r)
