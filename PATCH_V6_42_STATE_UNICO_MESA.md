# PATCH v6.42 — State único Mesa + auditoria das abas

## Diagnóstico corrigido
- Lagrange estava usando uma escala/objetivo que não conversava com a Fronteira.
- Backtesting podia aparecer vazio na tela e com valores no PDF por divergência de cache.
- Sensibilidade ainda podia parecer constante porque reaproveitava leituras em vez de recalcular o pacote completo.
- PDF podia refletir estados diferentes das abas.

## Correções
- Criado state único `_mesa_unified_state` para UI, resumo e PDF.
- Fronteira marca como estrela somente o maior ponto VNP-viável.
- Lagrange passa a usar o mesmo domínio da Fronteira: `x = % alocação derivativa viável`.
- Lambda passa a ser leitura diagnóstica de inclinação local no limite viável.
- Sensibilidade recalcula prêmio, caixa, VNP, cap, spread e x viável a cada ponto.
- Backtesting recompõe retornos a partir de `_market_history` quando `retornos` estiver vazio.
- PDF v6.42 exporta por capítulos, modo dark, e lê apenas o state institucional único.
- Exportação blindada contra booleano ambíguo de NumPy arrays.

## Validação
Executado `python -m compileall .` sem erro.
