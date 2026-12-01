# Martingale (e variações) em futuros com 10x, simulado em 3 anos de velas reais de 4h (máxima/mínima), 60 moedas.
# Ciclo: abre 1 posição; se o preço anda contra por X%, DOBRA a posição (até N níveis); fecha tudo quando o preço volta Y% acima do preço médio.
# Conservador: se numa mesma vela o preço toca o nível de dobrar e o alvo, assume que dobrou primeiro. Liquidação da conta inteira (margem cruzada, capital único).
import json, os, sys, datetime as dt
import numpy as np
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D0, "..", "risco3anos")); sys.path.insert(0, os.path.join(D0, "..", "confirmacao3anos"))
import risco
LEV = 10; MAINT = 0.005; FEE = 0.0005; MAXC = 180         # 180 velas de 4h = 30 dias
CONFIGS = [(N, s, tp) for N in (4, 6) for s in (0.01, 0.02) for tp in (0.005, 0.01)]

def ciclo(H, L, C, i0, side, N, s, tp):
    sg = 1 if side == "long" else -1; p0 = C[i0]; unit = LEV / (2 ** N - 1)         # capital = 1,0 ; notional total máximo = LEV
    fills = [(p0, unit)]; k = 1; fees = FEE * unit
    for j in range(i0 + 1, min(i0 + 1 + MAXC, len(C))):
        worst = L[j] if sg == 1 else H[j]; best = H[j] if sg == 1 else L[j]
        while k < N and (worst <= p0 * (1 - s * k) if sg == 1 else worst >= p0 * (1 + s * k)):
            pk = p0 * (1 - sg * s * k); fills.append((pk, unit * 2 ** k)); fees += FEE * unit * 2 ** k; k += 1
        q = sum(n / p for p, n in fills); notional = sum(n for p, n in fills); avg = notional / q
        eq = 1.0 + sg * q * (worst - avg) - fees
        if eq <= MAINT * q * worst: return "liquidada", -100.0, j - i0, k
        tpp = avg * (1 + sg * tp)
        if (best >= tpp) if sg == 1 else (best <= tpp): return "alvo", (sg * q * (tpp - avg) - fees - FEE * q * tpp) * 100, j - i0, k
    last = C[min(i0 + MAXC, len(C) - 1)]; return "tempo", (sg * q * (last - avg) - fees - FEE * q * last) * 100, MAXC, k

def rodar(S):
    res = {}
    for s_, rows in S.items():
        a = np.array(rows); T, H, L, C = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        for i0 in range(0, len(C) - 12, 6):                    # um ciclo novo por dia, por moeda, por lado
            ano = dt.datetime.fromtimestamp(T[i0] / 1000, dt.UTC).year
            for side in ("long", "short"):
                for cf in CONFIGS:
                    r = ciclo(H, L, C, i0, side, *cf); res.setdefault((side, cf), []).append((r[0], r[1], r[2], r[3], ano, int(T[i0])))
    out = []
    for (side, cf), L_ in sorted(res.items()):
        st = np.array([x[0] for x in L_]); pn = np.array([x[1] for x in L_]); du = np.array([x[2] for x in L_])
        # erro por buckets de 7 dias (ciclos da mesma semana são correlacionados)
        bk = {}
        for x in L_: bk.setdefault(x[5] // (7 * 86400000), []).append(x[1])
        bm = np.array([np.mean(v) for v in bk.values()])
        out.append(dict(lado=side, niveis=cf[0], distancia_dobrar_pct=cf[1] * 100, alvo_pct=cf[2] * 100, ciclos=len(L_), pct_alvo=float((st == "alvo").mean() * 100), pct_liquidada=float((st == "liquidada").mean() * 100),
                        pct_tempo=float((st == "tempo").mean() * 100), media_pct_capital_por_ciclo=float(pn.mean()), ic95=float(1.96 * bm.std() / np.sqrt(len(bm))), mediana_pct=float(np.median(pn)), pior_pct=float(pn.min()),
                        duracao_media_dias=float(du.mean() / 6), por_ano={str(y): dict(liquidada_pct=float(np.mean([x[0] == "liquidada" for x in L_ if x[4] == y]) * 100), media_pct=float(np.mean([x[1] for x in L_ if x[4] == y]))) for y in sorted(set(x[4] for x in L_))}))
    return out

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(4); n = 6 * 700; T0 = 1_700_000_000_000; S = {}
        for s in ["AAAUSDT", "BBBUSDT"]:
            c = 100 * np.exp(np.cumsum(rs.normal(0, .012, n))); S[s] = [(T0 + i * 14400000, float(c[i] * 1.004), float(c[i] * .996), float(c[i])) for i in range(n)]
        for x in rodar(S)[:4]: print(x["lado"], x["niveis"], x["distancia_dobrar_pct"], x["alvo_pct"], round(x["pct_alvo"], 1), round(x["pct_liquidada"], 1), round(x["media_pct_capital_por_ciclo"], 2)); sys.exit()
    import datetime
    hoje = datetime.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12); ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    S = risco.carregar(ini, fim); out = rodar(S)
    os.makedirs("resultados", exist_ok=True); json.dump(dict(versao="martingale v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), moedas=len(S), resultados=out), open("resultados/martingale_3anos.json", "w"), indent=1)
    for x in out: print(x["lado"], "N", x["niveis"], "dobra", x["distancia_dobrar_pct"], "alvo", x["alvo_pct"], "| alvo%", round(x["pct_alvo"], 1), "liquidada%", round(x["pct_liquidada"], 2), "tempo%", round(x["pct_tempo"], 1), "| media/ciclo", round(x["media_pct_capital_por_ciclo"], 3), "±", round(x["ic95"], 3), "mediana", round(x["mediana_pct"], 3), "pior", round(x["pior_pct"], 1), "dur(d)", round(x["duracao_media_dias"], 1))
