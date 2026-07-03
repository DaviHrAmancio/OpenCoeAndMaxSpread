# PATCH v6.30 — Hotfix Mesa sem pernas + ZIP com pasta raiz

## Correções aplicadas

1. **COE Mesa não roda mais sem pernas derivativas configuradas**
   - Antes, a Mesa podia seguir para Lagrange sem pernas e gerar `K = 0`, causando `ZeroDivisionError` em Black-Scholes.
   - Agora, ao clicar em otimizar sem montar a estrutura, o app mostra aviso claro e não executa a pipeline.

2. **Lagrange da Mesa agora usa as pernas livres reais**
   - Removido uso de `K_put/K_call` default no cálculo de Lagrange da Mesa.
   - O cálculo passa a usar `mesa_legs`, custo líquido da estrutura, payoff esperado por perna e regra VNP + fee.
   - A estrela operacional segue a maior alocação derivativa viável, coerente com a lógica de mesa.

3. **Tratamento de erro Tkinter corrigido**
   - Corrigido `NameError: cannot access free variable 'e'` capturando a mensagem da exceção antes do callback `after()`.

4. **Black-Scholes blindado contra S/K inválidos**
   - `FinancialEngine.bs_price()` e `FinancialEngine.greeks()` agora retornam valores seguros quando `S <= 0` ou `K <= 0`, evitando divisão por zero em qualquer chamada acidental.

5. **Entrega ZIP com pasta raiz**
   - O arquivo ZIP agora contém uma pasta principal `coe_pof_modularizado_quant_v6_30_hotfix_mesa_sem_pernas/`, em vez de soltar os arquivos direto ao extrair.

## Validação

- `python -m compileall .` executado sem erro.
- Teste de Black-Scholes com `K=0` retorna seguro.
- Teste de Monte Carlo da engine comum retorna matriz finita.

## Observação operacional

A Mesa agora nasce zerada e exige montagem explícita da estrutura derivativa na aba **Configuração Derivativo** antes de rodar otimização, Monte Carlo, LSM, Americana ou Lagrange.
