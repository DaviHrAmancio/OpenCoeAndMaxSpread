# Patch v6.15 — Engine comum + LSM/Americana no COE Mesa

## Objetivo
Preservar o front do COE Mesa legado, mas fazer as rotinas quantitativas críticas apontarem para o motor modular oficial do Open COE.

## Alterações
- `ui/mesa_legacy_frame.py`
  - Importa `core.financial_engine.FinancialEngine`.
  - `bs_put` e `bs_call` agora delegam para `FinancialEngine.bs_price`.
  - Monte Carlo do COE Mesa passa a usar `FinancialEngine.monte_carlo`.
  - Adicionadas abas:
    - `LSM Temporal`
    - `Americana`
  - LSM temporal permite simular uma estrutura formada no passado e projetar do spot atual até o vencimento.
  - Americana usa exercício antecipado com zeragem imediata, alinhado ao conceito usado no Open COE.

- `core/financial_engine.py`
  - Adicionado `lsm_american_option` como motor LSM headless compartilhado.
  - Adicionado `americana_zeragem_summary` como motor de exercício antecipado com zeragem.

## Não alterado
- Não mexe no front original do Open COE.
- Não mexe no PDF.
- Não muda regra temporal da operação.
- Não muda a lógica de otimização de spread do COE Mesa.

## Validação
- `python -m compileall .` executado sem erro.
