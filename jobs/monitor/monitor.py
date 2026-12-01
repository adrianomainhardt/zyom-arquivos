# Monitor ao vivo (teste SEM dinheiro) da hipótese pré-registrada de cascata de liquidação.
# A cada ~5 min: busca velas de 5 min de 30 perpétuos na OKX (a Binance bloqueia o GitHub), procura queda violenta com volume muito acima do normal
# e registra uma entrada de TESTE (compra). Depois de 4h registra o resultado, com taxa 0,10% ida e volta e 10x de alavancagem. Não envia ordem nenhuma.
import csv, json, math, os, sys, time, datetime as dt, urllib.request
import numpy as np
MOEDAS = "BTC ETH BNB SOL XRP DOGE ADA TRX AVAX LINK DOT LTC BCH ATOM UNI ETC XLM NEAR FIL APT ARB OP INJ SUI AAVE MKR RUNE SAND MANA AXS".split()
Z_LOG, Z_PRIM, VM, HOLD_MIN, COOL_MIN, CUSTO, LEV = 3.0, 5.0, 3.0, 240, 60, 0.10, 10
LIQ = 100 / LEV - 0.5
PASTA = "resultados"; LEDGER = os.path.join(PASTA, "cascata_ao_vivo.csv"); RESUMO = os.path.join(PASTA, "cascata_ao_vivo_resumo.json")
COLS = ["id", "moeda", "t_sinal", "ts_entrada", "preco_entrada", "z", "vol_x", "primaria", "status", "preco_saida", "ret_pct", "mae_pct", "liquido_pct", "margem10x_pct", "liquidada"]

def velas(inst):
    u = f"https://www.okx.com/api/v5/market/candles?instId={inst}&bar=5m&limit=300"
    for tent in range(3):
        try:
            with urllib.request.urlopen(u, timeout=20) as r: d = json.load(r)
            rows = [x for x in d.get("data", []) if x[8] == "1"]      # só velas fechadas
            rows.sort(key=lambda x: int(x[0]))
            return [(int(x[0]), float(x[2]), float(x[3]), float(x[4]), float(x[7])) for x in rows]  # ts, high, low, close, volume em USDT
        except Exception: time.sleep(1.5)
    return []

def ler():
    if not os.path.exists(LEDGER): return []
    with open(LEDGER, newline="") as f: return list(csv.DictReader(f))

def gravar(rows):
    os.makedirs(PASTA, exist_ok=True)
    with open(LEDGER, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); [w.writerow({c: r.get(c, "") for c in COLS}) for r in rows]

def detectar(v):
    if len(v) < 290: return None
    c = np.array([x[3] for x in v]); q = np.array([x[4] for x in v]); i = len(v) - 1
    r5 = c[1:] / c[:-1] - 1; sd = r5[-288:].std() * math.sqrt(3)
    if not sd > 0: return None
    r15 = c[i] / c[i - 3] - 1; z = r15 / sd; vr = q[i - 2:i + 1].sum() / (q[-288:].mean() * 3 + 1e-9)
    return (z, vr, c[i], v[i][0]) if z <= -Z_LOG and vr >= VM else None

def fechar(rows, cache, agora_ms):
    for r in rows:
        if r["status"] != "aberta": continue
        t_ent = int(r["ts_entrada"]); alvo = t_ent + HOLD_MIN * 60000
        if agora_ms < alvo + 5 * 60000: continue
        v = cache.get(r["moeda"]) or velas(r["moeda"] + "-USDT-SWAP"); cache[r["moeda"]] = v
        sai = [x for x in v if x[0] == alvo]
        if not sai:
            if agora_ms > alvo + 20 * 3600000: r["status"] = "sem_dados"
            continue
        janela = [x for x in v if t_ent < x[0] <= alvo]; p0 = float(r["preco_entrada"]); p1 = sai[0][3]
        mae = (1 - min(x[2] for x in janela) / p0) * 100 if janela else 0.0; ret = (p1 / p0 - 1) * 100; liq = mae >= LIQ
        r.update(status="fechada", preco_saida=p1, ret_pct=round(ret, 4), mae_pct=round(mae, 3), liquido_pct=round(ret - CUSTO, 4),
                 margem10x_pct=round(-100.0 if liq else (ret - CUSTO) * LEV, 3), liquidada=int(liq))

def resumo(rows):
    def blk(sel):
        f = [r for r in sel if r["status"] == "fechada"]
        if not f: return dict(fechadas=0, abertas=sum(1 for r in sel if r["status"] == "aberta"))
        x = np.array([float(r["liquido_pct"]) for r in f]); m = np.array([float(r["margem10x_pct"]) for r in f])
        return dict(fechadas=len(f), abertas=sum(1 for r in sel if r["status"] == "aberta"), liquido_medio_pct=float(x.mean()), ic95_pct=float(1.96 * x.std() / math.sqrt(len(x))) if len(x) > 1 else None,
                    acerto_pct=float((x > 0).mean() * 100), retorno_margem_10x_medio_pct=float(m.mean()), liquidadas_pct=float(np.mean([int(r["liquidada"]) for r in f]) * 100))
    return dict(atualizado=dt.datetime.now(dt.UTC).isoformat(), regra="queda de 15 min >= 5 desvios + volume >= 3x, compra, segura 4h, taxa 0,10%, 10x",
                primaria=blk([r for r in rows if r["primaria"] == "1"]), todas_z3=blk(rows), aviso="TESTE SEM DINHEIRO. Veredito só com 20+ fechadas da primaria.")

def main(velas_fn=velas):
    global velas; velas = velas_fn
    rows = ler(); agora = int(time.time() * 1000); cache = {}; novos = 0
    for m in MOEDAS:
        v = velas(m + "-USDT-SWAP"); cache[m] = v
        if not v: continue
        ev = detectar(v)
        if not ev: continue
        z, vr, p, ts = ev
        if agora - ts > 25 * 60000: continue                                              # dado velho
        if any(r["moeda"] == m and agora - int(r["ts_entrada"]) < COOL_MIN * 60000 for r in rows): continue
        rows.append(dict(id=f"{m}-{ts}", moeda=m, t_sinal=dt.datetime.fromtimestamp(ts / 1000, dt.UTC).isoformat(), ts_entrada=ts, preco_entrada=p, z=round(z, 2), vol_x=round(vr, 2),
                         primaria=int(z <= -Z_PRIM), status="aberta")); novos += 1
    antes = json.dumps([r.get("status") for r in rows]); fechar(rows, cache, agora)
    mudou = novos > 0 or antes != json.dumps([r.get("status") for r in rows]) or not os.path.exists(LEDGER)
    agora_dt = dt.datetime.now(dt.UTC); bate = agora_dt.hour % 6 == 0 and agora_dt.minute < 5     # sinal de vida a cada 6 h
    if mudou or bate:
        gravar(rows); json.dump(resumo(rows), open(RESUMO, "w"), indent=1)
    print("novos sinais:", novos, "| total:", len(rows), "| gravou:", mudou or bate)

if __name__ == "__main__":
    if sys.argv[1:] == ["teste"]:
        rs = np.random.default_rng(3); agora = int(time.time() * 1000); base = agora - agora % 300000 - 300000
        def fake(inst):
            n = 300; ts = [base - (n - 1 - k) * 300000 for k in range(n)]; c = 100 * np.exp(np.cumsum(rs.normal(0, .0015, n)))
            if inst.startswith("SOL"): c[-3:] *= np.array([.995, .985, .96])     # flush forçado
            q = rs.uniform(1e5, 2e5, n); q[-3:] *= 8 if inst.startswith("SOL") else 1
            return [(ts[k], c[k] * 1.001, c[k] * .999, c[k], q[k]) for k in range(n)]
        PASTA = "/tmp/mon"; LEDGER = PASTA + "/l.csv"; RESUMO = PASTA + "/r.json"; main(fake); main(fake)
        print(open(LEDGER).read()[:400])
        rows = ler(); rows[0]["ts_entrada"] = str(agora - 250 * 60000); rows[0]["preco_entrada"] = "100"; gravar(rows)   # força fechamento
        def fake2(inst): v = fake(inst); return [(agora - 250 * 60000 + 240 * 60000 if k == 299 else x[0], *x[1:]) for k, x in enumerate(v)] if False else v
        sys.exit()
    main()
