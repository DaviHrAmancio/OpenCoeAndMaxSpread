# v6.8 — PDF: layout sem vazamento + refresh de curva de vol

## Correções

1. **Texto do PDF não vaza mais das caixas/tabelas**
   - Células de tabela agora usam `Paragraph` com quebra automática.
   - Larguras de tabela acima da área útil do A4 são redimensionadas proporcionalmente.
   - Textos longos do anexo são quebrados em blocos menores.
   - Tabelas estreitas, como Americana por perna, auditoria e diagnóstico, não devem mais invadir a margem ou sair da página.

2. **Exportar PDF força refresh quant da curva de volatilidade**
   - Ao clicar em Exportar PDF, o sistema recalcula a curva de volatilidade via Monte Carlo oficial da operação.
   - O refresh usa S0 oficial, taxa, volatilidade e DU oficial.
   - O estado de `lagrange_auto_*`, skew e convexidade é atualizado antes de gerar o resumo e o PDF.
   - O anexo auditável também é regenerado após o refresh, evitando divergência entre texto e gráfico.

3. **PDF exporter também tem defesa headless**
   - Mesmo se a UI não tiver replotado a curva, o `InstitutionalPDFExporter` recalcula a curva ao iniciar a exportação.

## Regra nova

O PDF não depende mais da ordem em que o usuário clicou nas abas. Ele recalcula os dados críticos antes de renderizar.
