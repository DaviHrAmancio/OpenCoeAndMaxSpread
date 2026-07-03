# Ajustes Quant v4 — Regra temporal e estruturador

## Regra temporal aplicada

A partir deste patch, os modelos principais devem usar exclusivamente o intervalo:

`data_inicio_operacao -> data_vencimento`

Isso vale para:

- Black-Scholes
- Monte Carlo
- Payoff
- Alocação de caixa
- CDI/IPCA
- Break-even
- Auditoria técnica
- Diagnóstico quantitativo

## Exceções permitidas

A data presente pode aparecer apenas em:

- LSM, quando usada como marco de regressão/atualização operacional;
- Lagrange, quando usada como apoio de atualização/regressão da curva.

## Ajustes feitos

- Removida a exposição de `data hoje`, `DU até início` e `DU restante calendário` das seções gerais do PDF.
- Dashboard agora usa `DU modelo` em vez de `DU restantes`.
- Capa e identificação reforçam que a cotação carregada é apenas informativa e não redefine S0/T.
- Monte Carlo agora mostra explicitamente `S0 simulado`, fonte do S0, horizonte `data_inicio→data_vencimento`, E[Payoff terminal], E[Resultado total], probabilidade de bater CDI e probabilidade de bater IPCA.
- Manual agora inclui seção de regra temporal.
- Footer, capa, seções do PDF e abas da UI incluem o estruturador: `Davi Henrique de Souza Amâncio`.
- Resumo executivo textual foi ajustado para remover uso geral da data presente e explicitar a regra temporal.

## Estruturador

Todas as abas e relatórios passam a exibir:

`Estruturador: Davi Henrique de Souza Amâncio`

## Auditoria rápida executada

- `python -m compileall -q .` executado com sucesso.
- Exportação PDF institucional testada em modo headless com estado simulado.
- Exportação do Manual PDF testada em modo headless com estado simulado.
