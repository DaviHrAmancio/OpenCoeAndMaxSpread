# Patch v6.25 — COE Mesa: temporalidade real, strike de formação e UX

## Diagnóstico
A interface havia melhorado, mas ainda havia risco conceitual no LSM/Americana da Mesa: o strike temporal podia continuar herdando o spot/configuração atual da operação, em vez de nascer da data de formação quando a estrutura fosse ATM/OTM. Isso distorcia a leitura de uma operação formada no passado e avaliada no presente.

## Correções
- LSM/Americana Mesa agora usam a regra temporal oficial:
  - data início → S0 de formação;
  - data presente → spot atual e início da projeção;
  - data vencimento → horizonte final.
- Para modo ATM, strike temporal = S0 de formação.
- Para modo OTM, strikes temporais são calculados a partir do S0 de formação e dos percentuais OTM.
- Prêmio temporal em modo BS passa a ser calculado como prêmio de formação: S0 + prazo total início→vencimento.
- Prêmio temporal em modo Manual permanece como prêmio original/operacional informado pelo operador.
- Americana usa a mesma base temporal do LSM.
- Plots de LSM/Americana receberam notas de auditoria, escala financeira e proporção mais legível.

## Auditoria automática adicionada
- alerta se DU futuro for inválido;
- alerta se S0/spot estiver zerado;
- alerta se sigma parecer percentual bruto;
- alerta se ATM temporal não estiver usando S0 de formação;
- alerta se escala operacional ou prêmio estiverem zerados;
- alerta quando DU passado = 0.

## Validação
Executado:

```bash
python -m compileall .
```

Sem erro de compilação.
