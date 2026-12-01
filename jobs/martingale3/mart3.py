# Martingale com velas de 1 MINUTO (a ordem dentro da vela quase não importa mais). 30 moedas, 2 anos, 10x, taxa 0,05% + derrapagem 0,05% por ordem.
# Para cada moeda e cada data de início (a cada 10 dias), roda um "bot" martingale por até 180 dias com o mesmo capital, composto.
# Pergunta: se alguém ligasse esse bot num dia qualquer, qual a chance de quebrar em 30 / 90 / 180 dias e com quanto sobraria?
import json, os, sys, datetime as dt
import numpy as np
from numba import njit
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D0, "..", "cascata3anos"))
import cascata as cs
LEV = 10.0; MAINT = 0.005; FEE = 0.0010; DIA = 1440; CHECK = np.array([30, 90, 180]) * DIA
CONFIGS = [(4, .01), (4, .02), (6, .01), (6, .02)]; TP = 0.01

@njit(cache=True)
def caminho(H, L, C, i0, fim, sg, N, s, tp, lev, maint, fee, check):
    cap = 1.0; i = i0; nchk = len(check); out = np.zeros(nchk); mineq = 1.0; ruina = -1
    ativo = False; sumq = 0.0; sumn = 0.0; fees = 0.0; k = 0; p0 = 0.0; unit = 0.0; ic = 0
    for j in range(i0, fim):
        if not (C[j] > 0): continue
        if not ativo:
            p0 = C[j]; unit = cap * lev / (2.0 ** N - 1.0); sumq = unit / p0; sumn = unit; fees = fee * unit; k = 1; ativo = True
        else:
            worst = L[j] if sg == 1 else H[j]; best = H[j] if sg == 1 else L[j]
            if not (worst > 0): continue
            kb = k
            while k < N and ((worst <= p0 * (1 - s * k)) if sg == 1 else (worst >= p0 * (1 + s * k))):
                pk = p0 * (1 - sg * s * k); n = unit * 2.0 ** k; sumq += n / pk; sumn += n; fees += fee * n; k += 1
            avg = sumn / sumq; eq = cap + sg * sumq * (worst - avg) - fees
            if eq < mineq: mineq = eq
            if eq <= maint * sumq * worst:
                ruina = j - i0; break
            if k == kb:
                tpp = avg * (1 + sg * tp)
                if (best >= tpp) if sg == 1 else (best <= tpp):
                    cap = cap + sg * sumq * (tpp - avg) - fees - fee * sumq * tpp; ativo = False
        while ic < nchk and (j - i0) >= check[ic]:
            if ativo and C[j] > 0:
                avg = sumn / sumq; out[ic] = cap + sg * sumq * (C[j] - avg) - fees
            else: out[ic] = cap
            ic += 1
    if ruina >= 0:
        for q in range(nchk):
            if ruina <= check[q]: out[q] = 0.0
    else:
        while ic < nchk:
            out[ic] = cap; ic += 1
    return ruina, out, mineq

def rodar(t0, A, horizonte=180):
    H, L, C = A["H"].astype(np.float64), A["L"].astype(np.float64), A["C"].astype(np.float64); nc, N = C.shape; res = {}
    passo = 10 * DIA; fimmax = horizonte * DIA
    for k in range(nc):
        if np.isfinite(C[k]).sum() < 100000: continue
        h, l, c = np.nan_to_num(H[k]), np.nan_to_num(L[k]), np.nan_to_num(C[k])
        for i0 in range(DIA, N - 30 * DIA, passo):
            fim = min(i0 + fimmax, N - 1); ano = dt.datetime.fromtimestamp((t0 + i0 * 60000) / 1000, dt.UTC).year
            for side, sg in (("long", 1), ("short", -1)):
                for cf in CONFIGS:
                    r, out, me = caminho(h, l, c, i0, fim, sg, cf[0], cf[1], TP, LEV, MAINT, FEE, CHECK)
                    res.setdefault((side, cf), []).append((r, out, me, ano, (fim - i0) // DIA))
    o = []
    for (side, cf), L_ in sorted(res.items()):
        d = {}
        for q, dias in enumerate((30, 90, 180)):
            v = np.array([x[1][q] for x in L_ if x[4] >= dias or x[0] >= 0]); rb = np.array([x[0] >= 0 and x[0] <= dias * DIA for x in L_ if x[4] >= dias or x[0] >= 0])
            if len(v) == 0: continue
            d[f"{dias}d"] = dict(caminhos=len(v), quebraram_pct=float(rb.mean() * 100), capital_mediana=float(np.median(v)), capital_p10=float(np.percentile(v, 10)), capital_p90=float(np.percentile(v, 90)), capital_media=float(v.mean()), acima_de_1_pct=float((v > 1).mean() * 100))
        o.append(dict(lado=side, niveis=cf[0], distancia_dobrar_pct=cf[1] * 100, alvo_pct=TP * 100, queda_maxima_mediana=float(np.median([x[2] for x in L_])), checkpoints=d,
                      quebra_por_ano={str(y): float(np.mean([x[0] >= 0 for x in L_ if x[3] == y]) * 100) for y in sorted(set(x[3] for x in L_))}))
    return o

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(5); nc = 3; N = 1440 * 260; c = 100 * np.exp(np.cumsum(rs.normal(0, .0007, (nc, N)), axis=1))
        A = {"C": c.astype(np.float32), "H": (c * 1.0003).astype(np.float32), "L": (c * .9997).astype(np.float32), "V": c.astype(np.float32)}
        for x in rodar(0, A)[:2]: print(x["lado"], x["niveis"], x["distancia_dobrar_pct"], {k: (round(v["quebraram_pct"], 1), round(v["capital_mediana"], 2)) for k, v in x["checkpoints"].items()}); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12); ini = (fim[0] - 2, fim[1]) if fim[1] > 1 else (fim[0] - 3, 12)
    t0, A = cs.carregar(ini, fim); print("moedas:", int(np.isfinite(A["C"]).any(axis=1).sum()), flush=True)
    out = rodar(t0, A); os.makedirs("resultados", exist_ok=True)
    json.dump(dict(versao="martingale 1min v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), resultados=out, aviso="30 moedas atuais (viés de sobrevivência); sem funding; derrapagem fixa 0,05%; alvo +1% sobre o preço médio; capital único composto; início a cada 10 dias"), open("resultados/martingale_1min.json", "w"), indent=1)
    for x in out: print(x["lado"], "N", x["niveis"], "dobra", x["distancia_dobrar_pct"], "| mineq(med)", round(x["queda_maxima_mediana"], 2), {k: (v["caminhos"], round(v["quebraram_pct"], 1), round(v["capital_mediana"], 2), round(v["capital_media"], 2), round(v["acima_de_1_pct"], 1)) for k, v in x["checkpoints"].items()}, "ano", {a: round(b, 1) for a, b in x["quebra_por_ano"].items()})
