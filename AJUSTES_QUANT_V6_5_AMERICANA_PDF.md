# Patch v6.5 — Americana integrada ao PDF e decisão operacional mais explícita

## Correções aplicadas

1. A seção Americana foi integrada ao PDF institucional.
2. A seção Americana foi integrada ao sumário do relatório.
3. O PDF agora inclui tabela de decisão operacional Americana:
   - decisão;
   - sinal operacional;
   - MC melhor dia;
   - LSM melhor dia;
   - carregar vencimento;
   - janela MC;
   - valor LSM;
   - ganho LSM vs carregar;
   - probabilidade de exercício antecipado.
4. O PDF agora inclui tabela por perna:
   - perna;
   - tipo;
   - ação;
   - strike;
   - melhor dia MC;
   - melhor dia LSM;
   - gatilho/fronteira aproximada;
   - valor LSM;
   - sinal por perna.
5. O PDF agora inclui gráficos da Americana:
   - Monte Carlo — caminhos do papel;
   - exercício por dia — MC vs carregar;
   - distribuição do dia ótimo — LSM;
   - carregar vs janela MC vs LSM.
6. O Manual Operacional agora explica a aba Americana, exercício antecipado e zeragem imediata.
7. A decisão da aba Americana ficou mais conservadora:
   - não transforma ganho marginal em ordem de exercício;
   - separa janela MC de confirmação LSM;
   - quando LSM concentra o exercício no vencimento, a decisão permanece CARREGAR.

## Regra operacional preservada

A aba Americana não usa book, lâmina, volume ou spread. Ela usa o preço da opção informado nas pernas e projeta o papel para comparar:

- carregar até o vencimento;
- exercer antes e zerar imediatamente o subjacente;
- janela projetada por Monte Carlo;
- fronteira aproximada por perna via LSM.

## Limitação mantida

Não há cálculo de margem B3 para venda descoberta, liquidez real, bid/ask ou venda da opção no mercado secundário.
