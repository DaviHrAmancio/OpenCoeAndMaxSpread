# Patch v6.10 — acabamento editorial do PDF

Correções aplicadas:

- Remove truncamento agressivo com reticências em tabelas críticas.
- Diagnóstico quantitativo passa a priorizar quebra de linha em vez de cortar frases.
- Anexo auditável ficou mais legível, com fonte maior, quebra controlada e separadores limpos.
- Separadores ASCII pesados do anexo não são mais renderizados como blocos densos.
- Mantido refresh automático da curva de volatilidade/smile/skew/convexidade antes da exportação PDF.

Este patch não altera cálculo, payoff, Monte Carlo, LSM, Americana, alocação por lote ou parâmetros quantitativos.
