# PATCH v6.36 — Temporalidade, engines Mesa e PDF institucional RV

## Correções principais

- Adicionada temporalidade operacional também na Configuração Geral:
  - Data de início da operação
  - Data presente
  - Data de vencimento
  - S0 da data de início
  - Spot presente
- Sincronização Yahoo Finance agora usa:
  - fechamento em ou antes da data de início para S0/prêmio/strike de formação;
  - fechamento em ou antes da data presente para spot atual/projeções;
  - vencimento para DU e horizonte.
- Prêmio BS da Configuração Derivativo agora é calculado pelo S0 da data de início e pelo prazo total início -> vencimento.
- Straddle ATM padrão, quando usado, nasce no S0 da data de início, não no spot presente.
- Monte Carlo Mesa passa a projetar do presente ao vencimento, preservando o prêmio/strike de formação.
- Sensibilidade reescrita para usar pernas livres e curva contínua, reduzindo serrilhado artificial de lote na curva Spread x Taxa.
- Lagrange reescrito para usar pernas livres, S0 de formação, prazo variável e curva contínua de alocação.
- PDF da Mesa expandido para formato institucional completo, com sumário, temporalidade, caixa/VNP, pernas, gregas, fronteira, payoff, MC e checklist.

## Validação executada

```bash
python -m compileall .
```

Compilação concluída sem erro de sintaxe.

## Observação institucional

O PDF separa fair value BS, simulação operacional de Monte Carlo, retorno cliente pós-cap/floor e spread econômico da mesa. Ainda exige validação externa de bid/ask, liquidez, hedge, clearing, margem, slippage e gap risk antes de preço executável.
