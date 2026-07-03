# PATCH v6.49 — Resumo/PDF institucional Mesa RV

Diagnóstico: o resumo e o PDF anteriores exportavam dados do app, mas ainda não se comportavam como memorando de mesa real. Faltavam separação entre viabilidade matemática, executabilidade de mercado, risco de hedge, pendências operacionais e leitura de comitê.

## Implementado

- Novo resumo institucional em formato de memorando de Mesa RV.
- Veredito separado em:
  - estrutura matematicamente viável sob VNP;
  - execução pendente por bid/ask/liquidez/custos;
  - reprecificação quando VNP/orçamento não fecha;
  - reprovação quando não há pernas.
- Checklist de bancabilidade:
  - VNP;
  - pernas livres;
  - preço executável;
  - cap/floor;
  - liquidez;
  - hedge;
  - operacional/compliance.
- PDF premium dark com capítulos por aba:
  1. Sumário executivo
  2. Configuração Geral
  3. Configuração Derivativo
  4. Fronteira de Eficiência
  5. Payoff Institucional
  6. Monte Carlo
  7. LSM Temporal / Americana
  8. Sensibilidade
  9. Lagrange
  10. Backtesting
  11. Análise Quant / Risco
  12. Glossário e limitações
- Tabelas institucionais com leitura de mesa, não apenas números.
- Gráficos exportados no PDF:
  - fronteira de eficiência;
  - payoff institucional;
  - sensibilidade;
  - Lagrange;
  - backtesting histórico quando disponível.
- PDF robusto contra `None`, arrays vazios e erro de truth value de NumPy.
- Não altera Open COE: patch aplicado apenas em `COEMesaLegacyFrame`.

## O que ainda exige validação real de mesa

O app continua sendo uma engine de estruturação e auditoria. Antes de apresentação comercial/executiva, a mesa precisa validar preço executável, bid/ask, liquidez, vencimento, lote, clearing, margem, custos, slippage, hedge dinâmico e documentação de suitability.
