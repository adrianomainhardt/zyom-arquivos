# Martingale (e variações) em futuros com 10x, simulado em 3 anos de velas reais de 4h (máxima/mínima), 60 moedas.
# Ciclo: abre 1 posição; se o preço anda contra por X%, DOBRA a posição (até N níveis); fecha tudo quando o preço volta Y% acima do preço médio.
# Conservador: se numa mesma vela o preço toca o nível de dobrar e o alvo, assume que dobrou primeiro. Liquidação da conta inteira (margem cruzada, capital único).
import json, os, sys, datetime as dt
import numpy as np
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D0, "..", "risco3anos")); sys.path.insert(0, os.path.join(D0, "..", "confirmacao3anos"))
import risco
LEV = 10; MAINT = 0.005; FEE = 0.0005 + 0.0005; MAXC = 180   # taxa 0,05% + derrapagem 0,05% por ordem         # 180 velas de 4h = 30 dias
CONFIGS = [(N, s, tp) for N in (4, 6) for s in (0.01, 0.02) for tp in (0.005, 0.01)]

def ciclo(H, L, C, i0, side, N, s, tp):
    sg = 1 if side == "long" else -1; p0 = C[i0]; unit = LEV / (2 ** N - 1)         # capital = 1,0 ; notional total máximo = LEV
    fills = [(p0, unit)]; k = 1; fees = FEE * unit
    for j in range(i0 + 1, min(i0 + 1 + MAXC, len(C))):
        worst = L[j] if sg == 1 else H[j]; best = H[j] if sg == 1 else L[j]
        k_antes = k
        while k < N and (worst <= p0 * (1 - s * k) if sg == 1 else worst >= p0 * (1 + s * k)):
            pk = p0 * (1 - sg * s * k); fills.append((pk, unit * 2 ** k)); fees += FEE * unit * 2 ** k; k += 1
        q = sum(n / p for p, n in fills); notional = sum(n for p, n in fills); avg = notional / q
        eq = 1.0 + sg * q * (worst - avg) - fees
        if eq <= MAINT * q * worst: return "liquidada", -100.0, j - i0, k
        if k > k_antes: continue                               # CONSERVADOR: se dobrou nesta vela, o alvo só vale a partir da próxima
        tpp = avg * (1 + sg * tp)
        if (best >= tpp) if sg == 1 else (best <= tpp): return "alvo", (sg * q * (tpp - avg) - fees - FEE * q * tpp) * 100, j - i0, k
    last = C[min(i0 + MAXC, len(C) - 1)]; return "tempo", (sg * q * (last - avg) - fees - FEE * q * last) * 100, MAXC, k

def rodar(S):
    out = []
    for side in ("long", "short"):
        for cf in CONFIGS:
            finais = []; ruinas = 0; ciclos = 0; porano = {}
            for s_, rows in S.items():
                a = np.array(rows); T, H, L, C = a[:, 0], a[:, 1], a[:, 2], a[:, 3]; cap = 1.0; i = 0; quebrou = False
                while i < len(C) - 12:
                    st, pnl, dur, k = ciclo(H, L, C, i, side, *cf); ciclos += 1
                    ano = dt.datetime.fromtimestamp(T[i] / 1000, dt.UTC).year
                    if st == "liquidada": cap = 0.0; quebrou = True; ruinas += 1; porano[ano] = porano.get(ano, 0) + 1; break
                    cap *= 1 + pnl / 100; i += max(dur, 1) + 1
                finais.append(cap)
            f = np.array(finais)
            out.append(dict(lado=side, niveis=cf[0], distancia_dobrar_pct=cf[1] * 100, alvo_pct=cf[2] * 100, moedas=len(f), quebraram_pct=float(ruinas / len(f) * 100), quebras_por_ano=porano,
                            capital_final_mediana=float(np.median(f)), capital_final_media=float(f.mean()), capital_final_p25=float(np.percentile(f, 25)), capital_final_max=float(f.max()), ciclos=ciclos))
    return out

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(4); n = 6 * 700; T0 = 1_700_000_000_000; S = {}
        for s in ["AAAUSDT", "BBBUSDT"]:
            c = 100 * np.exp(np.cumsum(rs.normal(0, .012, n))); S[s] = [(T0 + i * 14400000, float(c[i] * 1.004), float(c[i] * .996), float(c[i])) for i in range(n)]
        for x in rodar(S)[:3]: print(x["lado"], x["niveis"], x["quebraram_pct"], round(x["capital_final_mediana"], 2)); sys.exit()
    import datetime
    hoje = datetime.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12); ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    S = risco.carregar(ini, fim); out = rodar(S)
    os.makedirs("resultados", exist_ok=True); json.dump(dict(versao="martingale v2 (conservador, sequencial, com derrapagem)", gerado_em=dt.datetime.now(dt.UTC).isoformat(), moedas=len(S), resultados=out), open("resultados/martingale2_3anos.json", "w"), indent=1)
    for x in out: print(x["lado"], "N", x["niveis"], "dobra", x["distancia_dobrar_pct"], "alvo", x["alvo_pct"], "| quebraram%", round(x["quebraram_pct"], 1), "| capital final mediana", round(x["capital_final_mediana"], 2), "media", round(x["capital_final_media"], 2), "p25", round(x["capital_final_p25"], 2), "max", round(x["capital_final_max"], 1), "| quebras/ano", x["quebras_por_ano"])
