# PATCH v6.27 — Configuração Geral + Configuração Derivativo na Mesa

- Separa a Mesa em duas abas: Configuração Geral e Configuração Derivativo.
- Remove o bloco straddle/strangle/ATM/OTM da configuração geral da Mesa.
- Adiciona editor de pernas livres no padrão Open COE: tipo, ação, strike, quantidade, prêmio e volatilidade.
- Mantém adicionar perna, excluir selecionada, limpar e criar straddle padrão como atalho operacional.
- Adiciona payoff visual da estrutura derivativa antes da otimização.
- A fronteira segue usando VNP 100% + fee/spread na largada como restrição e escolhe a maior alocação viável em derivativos.
- Mantém alertas para venda de opções: simulação aceita, mas política de margem/risco de clearing ainda precisa ser formalizada para uso de venda descoberta.
- Validação: compileall + auditoria sintética de pernas, payoff, custo líquido e fronteira.
