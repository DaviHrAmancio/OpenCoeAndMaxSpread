# Patch v6.12 — Interface COE Mesa integrada

## Diagnóstico
O Open COE atual está conceitualmente correto para operação aberta/CPF: caixa, prêmio, derivativos, payoff, CDI/IPCA, S0 na data de início e vencimento.

A necessidade nova é outra leitura operacional: **COE Mesa**, focada em emissão, spread, VNP, cap, orçamento de derivativos e otimização de alocação.

## O que foi implementado

- Botão/selector isolado no topo da aplicação principal:
  - `Open COE`
  - `COE Mesa`
- O modo `Open COE` preserva a interface existente.
- O modo `COE Mesa` abre uma janela isolada, sem contaminar as abas CPF/open.
- Nova engine modular:
  - `core/mesa_engine.py`
- Nova interface modular:
  - `ui/mesa_window.py`

## Abas criadas para COE Mesa

- Configuração
- Fronteira
- Monte Carlo
- Payoff
- Sensibilidade
- Lagrange
- Resumo

## Lógica adicionada

A engine COE Mesa considera:

- volume de emissão;
- valor da cota;
- spread alvo em percentual da emissão;
- VNP protegido;
- cap de ganho do cliente;
- strike ATM/OTM;
- precificação BS ou manual;
- custo real por par/lote;
- orçamento máximo de derivativos;
- regra estrutural: rendimento do caixa deve cobrir prêmio real + spread alvo;
- otimização de alocação em derivativos;
- Monte Carlo para retorno cliente e spread banco;
- sensibilidade do spread ótimo à volatilidade, taxa e prazo;
- multiplicador aproximado de Lagrange/preço-sombra.

## Importante

Este patch não altera a engine Open COE original. A integração foi feita de forma isolada para permitir validação antes dos próximos patches e antes do PDF de mesa.
