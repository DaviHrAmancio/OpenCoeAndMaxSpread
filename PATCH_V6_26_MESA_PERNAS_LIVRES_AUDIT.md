# PATCH v6.26 — COE Mesa com pernas livres no padrão Open COE

- Substitui o bloco ATM/OTM/Straddle/Strangle por editor de pernas livres.
- Cada perna aceita Tipo, Ação, Strike, Quantidade, Prêmio e Volatilidade.
- Fronteira, Monte Carlo e LSM passam a usar a estrutura multi-perna.
- A alocação ótima continua sendo a maior alocação em derivativos viável sob VNP + fee/spread reservado.
- Vendas são aceitas para simulação, mas geram alerta porque margem/risco de venda descoberta não está modelado como clearing.
- Validação executada com compileall e teste sintético de engine.
