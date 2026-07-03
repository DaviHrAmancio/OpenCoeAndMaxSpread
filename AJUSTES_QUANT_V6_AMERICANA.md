# AJUSTES QUANT V6 — Aba Americana

## Objetivo
Adicionar uma aba operacional chamada `Americana` para auditar exercício antecipado, carregamento até vencimento e liquidez dinâmica da estrutura.

## Regra temporal preservada
- BS, MC base, payoff, caixa, CDI/IPCA e auditoria continuam usando apenas `data_inicio → data_vencimento`.
- A aba Americana analisa pontos intermediários dentro do mesmo intervalo da operação.
- LSM e Lagrange continuam sendo os blocos que podem usar marco presente apenas como referência operacional de regressão/atualização.

## Funcionalidades adicionadas
- Nova aba: `🇺🇸 Americana`.
- Sincronização automática com S0, taxa, volatilidade, DU modelo e estrutura vigente.
- Monte Carlo separado para visualização dos caminhos de preço.
- Regressão LSM separada para estimar decisão de exercício antecipado.
- Análise por perna: Call/Put, Compra/Venda, strike, melhor dia MC, melhor dia LSM, valor esperado e decisão.
- Decisão agregada: carregar até vencimento vs exercer/liquidar antes.
- Gráficos separados:
  - Caminhos Monte Carlo.
  - Valor médio de exercício por dia.
  - Distribuição do dia ótimo por LSM.
  - Comparativo carregar vs Americana/LSM.
- Escala por lote padrão e quantidade inteira de estruturas executáveis.
- Menção ao estruturador Davi Henrique de Souza Amâncio.

## Observação técnica
A análise americana entregue aqui é uma auditoria operacional inicial. Ela trata o exercício antecipado por perna e permite uma leitura de valor potencial ao longo dos dias. Para uso institucional mais avançado, recomenda-se evoluir para:
- motor explícito de dividendos;
- custo de oportunidade por exercício;
- custo de liquidez/slippage;
- margem para posições vendidas;
- exercício conjunto ou sequencial por estratégia;
- fronteira ótima por tipo de opção.
