# PATCH v6.24 — Scroll, proporção visual e auditoria Mesa

## Alterações
- Todas as abas do COE Mesa passaram a ficar dentro de hosts roláveis.
- Plots deixam de tentar ocupar somente a altura visível da janela.
- LSM Temporal e Americana receberam figuras mais altas e proporcionais.
- Canvas Matplotlib agora respeita tamanho natural da figura dentro do scroll.
- Ajustados espaçamentos de subplots para reduzir sobreposição de títulos, eixos e legendas.
- Adicionada auditoria rápida `_audit_mesa_engines_snapshot()` para verificar unidade de sigma, fronteira, prêmio, escala e contratos.

## Não alterado
- Engine financeira principal.
- Fórmulas de Black-Scholes.
- Monte Carlo.
- LSM/Americana.
- Temporalidade início → presente → vencimento.
- Open COE.
- PDF institucional.
