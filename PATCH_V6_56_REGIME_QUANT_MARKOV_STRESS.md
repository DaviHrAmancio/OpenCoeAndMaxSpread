# PATCH V6.56 — Regime Quant / Markov Stress no Open COE

## Escopo
Patch cirúrgico na aba de Markov do **Open COE**. Nenhuma alteração intencional em COE Mesa, Monte Carlo, Black-Scholes, LSM, Americana, PDF ou fluxo de estruturação.

## O que mudou
A aba anterior de leitura macro foi convertida para:

**📉 Regime Quant / Markov Stress**

A lógica deixa de tratar o cenário como narrativa macro isolada e passa a classificar o **regime estatístico do próprio ativo**.

## Features usadas no regime
O motor usa as informações já abastecidas pelo app na série histórica do ativo:

- Retorno D-1
- Retorno D-5
- Retorno D-20
- Retorno D-60
- Volatilidade realizada 5, 20 e 60 pregões
- Drawdown 20 e 60 pregões
- Distância da média móvel de 20 pregões
- Distância da média móvel de 60 pregões
- Score robusto por z-score/MAD

## Regimes
- Stress Agudo
- Risk-off
- Neutro
- Risk-on
- Euforia

## Matriz de transição
A matriz de Markov segue ponderada por recência:

```text
peso = λ ** idade
```

onde idade 0 representa a transição mais recente. Assim, D-1/D-5 têm mais relevância do que D-90/D-252.

## Saídas da aba
- Regime D0 estimado
- Retornos D-1/D-5
- Retornos D-20/D-60
- Drawdown 20/60
- Probabilidade de stress no caminho
- P&L médio da estrutura, se houver pernas no Open COE
- Tabela de features atuais
- Matriz de transição ponderada
- Cone de preços condicionado por regime
- Distribuição de preço final
- Probabilidade de regime no horizonte

## Arquivos alterados
- `core/markov_engine.py`
- `ui/main_window.py`
- `core/app_state.py` apenas comentário de estado interno

