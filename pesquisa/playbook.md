# Playbook de pesquisa (Zyom) — método fixo

Regras definidas com o Adriano em 01/12/2026:
- Taxa: padrão da Binance Futuros (taker 0,05% por lado = 0,10% ida e volta; maker 0,02%). Teste também com custo dobrado.
- Alavancagem nos testes: 10x (liquidação ≈ 9,5% contra a posição). Todo teste reporta o retorno sobre a MARGEM, com liquidação.
- Só dinheiro de verdade depois de: passar nos 7 portões + 20 operações de teste ao vivo sem dinheiro batendo com o backtest.
- Nenhum serviço pago. Rodamos no GitHub Actions (gratuito) com dados de data.binance.vision.

## Os 7 portões (toda ideia precisa passar por todos)
1. Motivo: quem perde e por quê, escrito ANTES do teste.
2. Custos: taxa real + deslizamento; continua positivo com o dobro.
3. Fora da amostra: descobrir numa parte do tempo, confirmar em outra sem ajustar (holdout / walk-forward).
4. Robustez: parâmetros vizinhos e mercado subindo/lateral/caindo.
5. Sorte: controle aleatório (placebo) e correção pelo número de variantes testadas.
6. Linha de base: supera comprar-e-segurar / entrada aleatória com a mesma saída.
7. Amostra: pelo menos 100 operações independentes fora da amostra.

## Regras de ouro
Sem motivo, sem teste. Sem os 7 portões, sem setup. Sem EV positivo depois de custos, sem trade. Sem stop (ou liquidação calculada), sem trade. "Sem trade agora" é resposta válida.
Cada rodada registra quantas variantes foram testadas (search_log.md).
