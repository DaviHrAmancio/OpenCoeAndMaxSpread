# Patch v6.44 — P&L por perna / LSM Mesa

Correção conceitual da aba LSM Temporal do COE Mesa.

## Alterações
- P&L por perna agora usa uma única convenção: `PV(payoff terminal) - prêmio de formação`.
- Barras por perna agora decompõem: prêmio caixa, valor MC PV e valor LSM PV.
- Curva de P&L, distribuição e stress usam a mesma convenção em valor presente.
- `leg_results` agora armazena `premium_cash`, `mc_value_total`, `lsm_value_total`, `pnl_mc` e `pnl_lsm`.

## Motivo
A versão anterior misturava leitura de payoff no vencimento com barras de valor presente, gerando gráfico visualmente estranho e difícil de auditar.
