# Cemitério de ideias (não reutilizar sem mudança de regime)

Todas testadas em 60 (ou 30) contratos USDT-M da Binance, 2023-11 a 2026-10 (exceto fluxo: 2024-11 a 2026-11). Moedas = lista atual (viés de sobrevivência).

| Ideia | Teste | Resultado |
|---|---|---|
| Regra do app (EMA/RSI/volume, BTC 1h) | backtest 14d e lab 90d | sem vantagem |
| Momentum cross-section 14d, segura 24h (8L/8S) | 3 anos | +0,106% bruto ±0,08; líquido taxa +0,03; com deslizamento negativo; só funciona com BTC subindo |
| Reversão 1/3/7 dias | 3 anos, holdout | negativa |
| Funding extremo (vende alto, compra baixo) | 3 anos, 60 e 30 moedas | +0,24% (60) ou +0,04% (30) no holdout; instável; não confirma |
| Posicionamento: OI, fluxo taker 4h, long/short grandes vs multidão | 3 anos, holdout | 0/16 confirmadas |
| Fluxo taker minuto a minuto (segue e contra) | 2 anos, 12 combinações | ±0,01% bruto contra custo 0,08–0,16% |
| Cascata de liquidação (proxy 1 min): compra após flush, vende após squeeze; 18 combinações, taxa 0,10% | 2 anos, 197 mil eventos | squeeze (vender depois de alta violenta): perde em todas. flush (comprar depois de queda violenta): exploração negativa, holdout positivo (+0,15% a +0,33% bruto em 4h); 1 combinação passou no holdout sozinha (σ≥5, 4h), mas com exploração negativa e sem correção por 18 testes: NÃO confirmada. Hipótese pré-registrada para teste ao vivo. |
| Martingale 10x (dobra a posição a cada queda de 1% ou 2%, 4 ou 6 níveis, alvo +1% sobre o preço médio), long e short | 2 anos, velas de 1 min, 30 moedas, caminhos compostos por data de início | quebra (liquidação da conta) em 51–89% dos caminhos em 30 dias, 85–98% em 90 dias, 95–99% em 180 dias; capital médio em 30 dias 0,24–0,75 do inicial. Com velas de 4h e ordem otimista parecia lucrativo: era artefato da ordem dentro da vela. |
| Modelo ML (Ridge+HGB) com todas as variáveis, walk-forward | 729 dias OOS | +0,06% ±0,12 bruto; líquido negativo |

Variantes testadas até aqui (aprox.): 230. Qualquer achado novo precisa vencer esse volume de testes.
