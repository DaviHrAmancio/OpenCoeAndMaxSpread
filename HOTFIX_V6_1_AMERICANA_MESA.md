# HOTFIX v6.1 — Americana operável para visão quant de mesa

## Correção crítica
- Corrigido erro de interface em CustomTkinter: uso indevido de `color=` em `.configure()`.
- Substituído por `text_color=`, que é o argumento correto para `CTkLabel`.

## Aperfeiçoamentos adicionados na aba Americana
- Campo `Dividend yield q (% a.a.)` para ajustar o drift da simulação americana: `drift = r - q`.
- Campo `Slippage exercício (% intrínseco)` para penalizar exercício/assignment antecipado.
- Campo `Custo fixo exercício/assignment (R$)` para simular fricção operacional.
- LSM continua descontando por `r` e usa data presente somente como marco operacional.
- Monte Carlo da aba Americana permanece separado do MC institucional do relatório.
- P&L de exercício antecipado passa a descontar prêmio, slippage e custo fixo.
- A aba preserva lote padrão e número inteiro de estruturas executáveis.

## O que ainda não foi adicionado
- Modelo real de livro de ofertas / liquidez por série.
- Cálculo de margem B3 para posições vendidas.
- Dividendos discretos por data ex-dividendo.
- Volatilidade local/estocástica.
- Curva real de prêmio de opção para liquidação no mercado secundário.

## Observação de mesa
Esta versão é operacional para análise comparativa entre carregar, exercer/assignment e liquidação antecipada aproximada por LSM. Não substitui cálculo de margem/risco de bolsa em venda descoberta.
