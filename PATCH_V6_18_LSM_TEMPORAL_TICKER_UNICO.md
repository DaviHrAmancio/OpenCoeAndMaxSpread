# PATCH v6.18 — LSM/MC Temporal com ticker único da operação

## Escopo
Hotfix estrutural do COE Mesa para remover ambiguidade operacional entre ticker da configuração e ticker da aba LSM.

## O que mudou
- A aba LSM Temporal deixou de ter input próprio de ticker.
- O ticker usado no LSM/Americana agora é sempre o ticker da aba Configuração do COE Mesa.
- O abastecimento Yahoo usa a tríade temporal:
  - data de início da operação → S0 de formação;
  - data presente → spot atual;
  - data de vencimento → horizonte futuro.
- O Monte Carlo temporal agora monta caminho completo:
  - trecho realizado/determinístico: início → presente;
  - trecho simulado: presente → vencimento.
- A regressão LSM e a análise Americana continuam rodando economicamente do presente ao vencimento, porque exercício passado não é decisão operacional presente.
- Americana usa exatamente os mesmos inputs do LSM Temporal.

## Regra preservada
- Open COE não foi alterado.
- PDF não foi alterado.
- Engine comum continua sendo `core.financial_engine.FinancialEngine`.
- Black-Scholes, Monte Carlo, LSM e Americana seguem centralizados na engine comum.

## Validação
- `python -m compileall .` executado sem erro.
