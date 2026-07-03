# PATCH v6.53 — Lagrange/Backtesting no resumo e PDF

## Diagnóstico corrigido
- A aba **Sensibilidade** aparecia como vazia quando a otimização ainda não recalculava todos os estados downstream.
- **Lagrange** podia não ser persistido no resumo/PDF, apesar de existir como aba.
- **Backtesting** podia ficar apenas como placeholder e não entrava de forma gráfica no book PDF.
- O PDF anterior citava os blocos, mas não garantia gráfico/tabela de Lagrange e Backtesting.

## Correções aplicadas
- Pipeline de otimização robusto em 8 etapas, com `finally` garantindo destravamento do botão.
- Lagrange recalculado em grade mais leve, usando a mesma restrição da fronteira: VNP + spread + lote de 100.
- Backtesting forçado antes do resumo/PDF quando houver histórico suficiente.
- Resumo executivo agora inclui status e métricas de Lagrange e Backtesting.
- PDF institucional agora inclui capítulos explícitos:
  - Sensibilidade
  - Lagrange com superfície `L(x,T)`, `x*(T)` e `lambda*(T)`
  - Backtesting com pré-cap x pós-cap, distribuição histórica, spread capturado e caudas
- Se Backtesting não tiver histórico suficiente, o PDF registra a causa em vez de omitir a seção.

## Observação operacional
Backtesting depende de histórico longo do ticker no Yahoo Finance. Se o ativo tiver histórico curto ou falha de provedor, a seção aparece como indisponível com diagnóstico, não como ausência silenciosa.
