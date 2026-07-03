# PATCH V6.55 — Markov Macro no Open COE

## Diagnóstico

🔴 Problema grave corrigido: as projeções existentes tratavam o histórico como distribuição contínua/paramétrica, mas não havia uma camada explícita para mudança de regime macroeconômico. Em cenário de guerra, choque político, stress de commodities ou abertura abrupta de juros, D-1 pode conter mais informação operacional do que D-90. O modelo anterior não deixava isso auditável.

## O que foi adicionado

Nova aba exclusiva do **Open COE**:

- `🧭 Markov Macro`

A aba não é adicionada ao **COE Mesa** e não altera a lógica de Mesa.

## Motor quantitativo novo

Arquivo novo:

- `core/markov_engine.py`

Classe:

- `MarkovRegimeEngine`

Estados padrão por retorno diário:

1. Stress
2. Risk-off
3. Neutro
4. Risk-on
5. Euforia

## Regra quantitativa

A matriz de transição é estimada com ponderação exponencial por recência:

`peso = λ ** idade`

Onde:

- idade 0 = transição mais recente
- λ = decaimento informado na interface
- exemplo: λ = 0,97 faz D-90 pesar muito menos que D-1

## Recursos da aba

- Horizonte de projeção em DU
- Lookback histórico em pregões
- Decaimento de recência λ
- Número de simulações
- Seed
- Choque D0 manual em %
- Estado macro de D0 forçado:
  - Auto pelo último retorno
  - Stress macro / guerra
  - Risk-off
  - Neutro
  - Risk-on
  - Euforia

## Saídas

- Estado inicial usado
- Probabilidade de stress no caminho
- Probabilidade final de risk-off/stress
- Probabilidade de alta
- P50 do preço final
- P&L médio da estrutura POF, quando houver pernas montadas
- Matriz de transição ponderada
- Cone de preços por regimes
- Distribuição de preço final
- Probabilidade de regime no horizonte

## Importante

🟡 A cadeia de Markov não é tratada como “previsão causal de guerra”. Ela é uma camada de regimes. A utilidade está em tornar auditável a hipótese de que o mercado entrou em outro estado, em vez de esconder esse choque dentro de um Monte Carlo padrão.
