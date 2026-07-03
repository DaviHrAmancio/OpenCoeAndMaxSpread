# Patch v6.4 — Americana com fronteira de exercício por perna

## Objetivo
Refinar a aba Americana para não induzir decisão operacional errada. A aba agora diferencia:

- carregar até vencimento;
- janela projetada por Monte Carlo;
- decisão por LSM;
- gatilho/fronteira aproximada de preço por perna.

## Ajustes aplicados

1. Troca de decisão direta por sinal operacional
   - CARREGAR
   - JANELA PROJETADA
   - MONITORAR GATILHO

2. Resultado por perna expandido
   - tipo
   - ação
   - strike
   - melhor DU por MC
   - melhor DU por LSM
   - gatilho aproximado
   - valor LSM
   - decisão por perna

3. Gatilhos por tipo
   - Call: exercer/zerar se S >= gatilho projetado
   - Put: exercer/zerar se S <= gatilho projetado

4. Gráficos aprimorados
   - Monte Carlo de preço
   - exercício por dia MC vs carregar
   - distribuição de exercício LSM com linha do vencimento
   - comparação carregar vs janela MC vs LSM

5. Diagnóstico mais honesto
   - Quando MC mostra uma janela favorável, mas LSM prefere vencimento, a aba não recomenda exercício imediato.
   - O sistema mostra que existe janela projetada, mas a decisão passa a ser monitoramento de gatilho.

## Limite técnico
A aba ainda não usa book, bid/ask, volume, open interest, margem B3, dividendos discretos ou microestrutura de mercado. A proposta é exercício + zeragem com base na projeção do papel, não venda da opção no mercado secundário.
