
# PATCH v6.38 - COE Mesa RV

Correções:
- Tesouro Direto: fallback ANBIMA/local limpo quando API retorna 403.
- Temporalidade: S0 da data de início alimenta strike ATM e prêmio de formação.
- Configuração Derivativo: prêmio BS recalculado em tempo real pela data de início.
- LSM/Americana: sincronização de ticker/datas corrige erro de estado desatualizado.
- Sensibilidade: curva contínua para remover serrilhado artificial de lotes inteiros.
- Lagrange: superfície contínua com prazos densos e preço-sombra suavizado.
- PDF Mesa RV: formato expandido inspirado no Open COE, com sumário e seções completas.
