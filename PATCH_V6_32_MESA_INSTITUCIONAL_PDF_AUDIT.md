# PATCH v6.32 — COE Mesa Institucional + PDF + Auditoria de Engines

## Diagnóstico aplicado
A Mesa já tinha front mais organizado, mas ainda misturava leitura de cliente, mesa, cap, caixa, prêmio e spread em algumas saídas. Este patch cria uma camada institucional única para consolidar métricas e exportação.

## Alterações principais

### 1. Fonte única institucional
Adicionado `_collect_institutional_state()` para separar:
- estrutura derivativa
- caixa
- VNP
- cap/floor
- spread econômico da mesa
- retorno cliente
- Monte Carlo
- gregas agregadas

### 2. Monte Carlo Mesa revisado
`_calc_mc()` agora guarda explicitamente:
- retorno cliente pós-cap/floor
- spread de cap
- spread total da mesa
- payoff bruto derivativo
- retorno bruto caixa + derivativo

### 3. Payoff institucional Mesa
`_plotar_payoff()` foi substituído por painel 2x2:
- P&L líquido derivativo
- retorno cliente pós-cap/floor
- bruto vs cliente, com área retida pela mesa
- spread econômico da mesa

### 4. Relatório executivo Mesa
`_gerar_relatorio_completo()` agora gera relatório textual institucional com:
- resumo executivo
- configuração geral
- pernas livres
- fronteira
- Monte Carlo
- gregas
- diagnóstico quant
- resumo para comitê/mesa RV

### 5. Exportação PDF institucional
`_download_relatorio()` agora exporta PDF por padrão e também permite TXT.
Foi adicionada geração PDF via ReportLab com:
- capa/resumo executivo
- tabela de pernas
- gráfico de payoff cliente/mesa/derivativo
- fronteira
- Monte Carlo
- gregas
- checklist institucional

## Validação
Executado:

```bash
python -m compileall .
```

Sem erro de sintaxe.

## Limitação honesta
O sistema ainda não substitui política real de mesa para:
- bid/ask executável
- liquidez
- slippage
- custo de hedge dinâmico
- margem de clearing
- jump/gap risk

Esses itens agora aparecem explicitamente no relatório como validação obrigatória antes de apresentação como preço executável.
