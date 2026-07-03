# Patch v6.41 — COE Mesa RV

Correções principais:

- Pipeline de otimização refeito para não chamar versões antigas em cascata.
- Botão de otimização volta ao estado normal no `finally`.
- Lagrange e Backtesting passam a ser recalculados/plotados dentro do mesmo pipeline.
- Sensibilidade recalcula preço, prêmio, caixa, VNP, cap e spread a cada ponto.
- Correção conceitual do cap: usa E[min/max(bruto(ST), cap/floor)], não cap(E[payoff]).
- Fronteira recalculada com pernas livres e maior alocação viável.
- Backtesting usa pernas livres em vez de K_put/K_call antigos.
- PDF exportado em formato dark/premium, com sumário e capítulo para cada aba.
- Exportação blindada contra erro de booleano com arrays NumPy.

Validação: `python -m compileall .`
