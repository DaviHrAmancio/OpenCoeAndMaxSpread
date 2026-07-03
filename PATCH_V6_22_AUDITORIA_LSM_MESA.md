# Patch v6.22 — Auditoria LSM/Americana Mesa

Correções aplicadas:

1. Corrigida unidade da volatilidade no LSM/Americana do COE Mesa.
   - Antes: `sigma = self.vol_ewma` podia entrar como 43.42 em vez de 0.4342.
   - Depois: `sigma = self.vol_ewma / 100`.
   - Impacto: remove explosões absurdas no Monte Carlo, P&L 100% positivo artificial, gráficos achatados e valores LSM/MC inflados.

2. Relatórios e telas que escolhiam `argmax(spread)` agora usam `_frontier_idx()`.
   - A lógica operacional da mesa é maior alocação viável em derivativos mantendo VNP + fee, não maior sobra de caixa/spread.

3. Mantido o conceito temporal:
   - início → presente: histórico realizado/abastecimento;
   - presente → vencimento: Monte Carlo, LSM e Americana;
   - vencimento: payoff terminal e distribuição.

Não foram alterados Open COE, PDF institucional nem engine original de Monte Carlo/LSM.
