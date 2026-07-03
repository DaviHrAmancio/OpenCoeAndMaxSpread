# Ajustes Quant v6.9 — PDF editorial e quebras de página

## Correções aplicadas

1. **Cabeçalhos de tabela abreviados**
   - `Lotes/estr.` foi substituído por `Lotes/Estr.` para evitar quebra feia no meio da palavra.

2. **Quebra de palavra em tabelas**
   - Tabelas do PDF deixam de usar quebra agressiva estilo CJK em células comuns.
   - `splitLongWords=False` reduz cortes como `Lotes/es\ntr.`.
   - Textos longos recebem abreviações controladas.

3. **Separação editorial por páginas**
   - Estrutura de opções + payoff agora termina a página antes de Black-Scholes.
   - Black-Scholes passa a terminar a página antes de Monte Carlo.
   - LSM passa a terminar a página antes de Americana.
   - Isso evita páginas muito comprimidas e melhora leitura institucional.

4. **Refresh de curva preservado**
   - Mantida a correção do v6.8: exportar PDF recalcula smile/skew/convexidade via Monte Carlo oficial da operação antes de renderizar.

## Validação

- `python -m compileall .` executado com sucesso.
