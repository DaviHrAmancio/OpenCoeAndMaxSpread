# Auditoria Quant v3 — COE / POF

## Diagnóstico do PDF enviado

Falha crítica encontrada: o relatório permitia que uma operação com `data_inicio` posterior à `data_hoje` exibisse `Spot inicial` igual ao `Spot atual`, rotulando esse valor como se fosse preço histórico da data de início. Isso não é aceitável para mesa quant, porque uma data futura não possui cotação realizada.

## Correções aplicadas

1. `FinancialEngine.spot_at_date_info()`
   - Não usa preço posterior à data de início.
   - Usa último fechamento anterior ou igual à data de início quando existe histórico.
   - Se a data de início é futura, retorna status `future_start` e exige proxy auditado.

2. `AppState`
   - Adicionados campos:
     - `spot_inicio_fonte`
     - `spot_inicio_data`
     - `spot_inicio_status`
     - `temporal_alerts`

3. Busca de ativo
   - Agora classifica a fonte do S0.
   - Se `data_inicio > data_hoje`, o sistema registra alerta de pré-início.
   - S0 pode usar spot atual como proxy, mas isso fica explicitamente auditado.

4. PDF institucional
   - Separação clara entre:
     - `DU modelo` = data_inicio → vencimento;
     - `DU restante calendário` = data_hoje → vencimento;
     - `DU até início` = data_hoje → data_inicio.
   - Dashboard agora exibe fonte do S0.
   - Auditoria técnica informa se S0 é histórico ou proxy.
   - Diagnóstico quantitativo inclui status temporal.
   - VaR do dashboard agora usa distribuição MC terminal do payoff, e não grade uniforme de spot.

5. Resumo executivo textual
   - Texto corrigido para não afirmar que S0 é fechamento real quando for proxy.
   - Inclui fonte do S0 e status temporal.

## Pendências ainda relevantes

- Para uma mesa quant real, o ideal é permitir input manual explícito de S0 de montagem quando a operação ainda não começou.
- O sistema deveria bloquear ou exigir confirmação quando `data_inicio > data_hoje`.
- O relatório ainda não substitui uma validação de mercado real de volatilidade implícita, porque a curva é gerada por MC/Lagrange e não por cadeia real de opções.

## Status

- Compilação Python: OK.
- Teste de geração de relatório institucional: OK.
- Correção da inconsistência de data futura/S0: aplicada.
