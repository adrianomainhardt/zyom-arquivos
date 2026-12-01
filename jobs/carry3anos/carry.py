# Carry de funding (delta-neutral): COMPRA no spot e VENDE o mesmo valor no perpétuo. O preço se anula; sobra o funding recebido a cada 8h.
# Motivo (portão 1): quem compra perpétuo (alavancado, otimista) paga funding a quem vende. Quem perde: o comprador alavancado.
# Aqui medimos só o funding recebido menos os custos de abrir/fechar as duas pontas. Não mede risco de base (spread spot x perp) nem de corretora.
import json, os, sys, datetime as dt
import numpy as np
D0 = os.path.dirname(os.path.abspath(__file__))
for p in ("confirmacao3anos", "laboratorio3anos"): sys.path.insert(0, os.path.join(D0, "..", p))
import confirmacao as base
import lab
SEMANA = 21            # 21 liquidações de 8h = 7 dias
CUSTO_ENTRADA = 0.30   # % do valor: perp 0,05%x2 + spot 0,10%x2 (abre e fecha as duas pontas)

def avaliar(F, Q=5, LIM=0.0001):
    syms = [s for s, v in F.items() if len(v) > 200]
    ts = sorted(set(t for s in syms for t in F[s].keys()) )
    ts = [t for t in ts if t % (8 * 3600000) == 0]; idx = {t: i for i, t in enumerate(ts)}
    M = np.full((len(syms), len(ts)), np.nan)
    for k, s in enumerate(syms):
        for t, r in F[s].items():
            i = idx.get(t)
            if i is not None: M[k, i] = r
    sem = []; atual = set(); btc = syms.index("BTCUSDT")
    for a in range(SEMANA, len(ts) - SEMANA, SEMANA):
        tr = np.nanmean(M[:, a - SEMANA:a], axis=1); fut = np.nansum(M[:, a:a + SEMANA], axis=1) * 100
        ok = np.where(np.isfinite(tr) & (tr > LIM))[0]; top = list(ok[np.argsort(-tr[ok])][:Q]); novos = [k for k in top if k not in atual]
        if top:
            ret = float(np.mean([fut[k] for k in top])) - CUSTO_ENTRADA * len(novos) / len(top)
        else: ret = 0.0
        atual = set(top)
        sem.append((ts[a], ret, float(fut[btc]) - (CUSTO_ENTRADA if a == SEMANA else 0), len(top), len(novos)))
    r = np.array([x[1] for x in sem]); b = np.array([x[2] for x in sem]); anos = np.array([dt.datetime.fromtimestamp(x[0] / 1000, dt.UTC).year for x in sem])
    def apr(x): return float(x.mean() * 52)
    res = dict(semanas=len(sem), moedas=len(syms), carry_top5=dict(retorno_semanal_pct_do_valor=float(r.mean()), anualizado_pct_do_valor=apr(r), anualizado_pct_do_capital_total=apr(r) * 0.5, semanas_negativas_pct=float((r < 0).mean() * 100),
                pior_semana_pct=float(r.min()), por_ano={str(y): float(r[anos == y].mean() * 52) for y in sorted(set(anos))}),
               carry_btc=dict(anualizado_pct_do_valor=apr(b), anualizado_pct_do_capital_total=apr(b) * 0.5, por_ano={str(y): float(b[anos == y].mean() * 52) for y in sorted(set(anos))}))
    return res

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(1); H8 = 8 * 3600000; T0 = 1_700_006_400_000 // H8 * H8
        F = {s: {T0 + i * H8: float(rs.normal(0.0001, 0.0003)) for i in range(3 * 365)} for s in ["BTCUSDT"] + base.SYMS[1:20]}
        print(json.dumps(avaliar(F))[:500]); sys.exit()
    hoje = dt.date.today(); fim = (hoje.year, hoje.month - 1) if hoje.month > 1 else (hoje.year - 1, 12); ini = (fim[0] - 3, fim[1]) if fim[1] > 1 else (fim[0] - 4, 12)
    F = lab.carregar_f(ini, fim); res = avaliar(F)
    res.update(versao="carry v1", gerado_em=dt.datetime.now(dt.UTC).isoformat(), aviso="funding histórico de 60 perpétuos atuais (viés de sobrevivência); custo 0,30% por moeda nova (4 ordens); ignora risco de base, margem do perpétuo e risco da corretora; capital total = valor no spot + margem 1x no perpétuo")
    os.makedirs("resultados", exist_ok=True); json.dump(res, open("resultados/carry_3anos.json", "w"), indent=1); print(json.dumps(res, indent=1))
