# v6.7 — Trava de DU oficial na Americana

## Diagnóstico corrigido
A aba Americana podia exibir um melhor dia maior que o DU oficial da operação quando o campo manual de dias úteis ficava stale/cacheado após mudança de datas.

## Correções
- A aba Americana agora força S0, taxa, volatilidade e DU a partir da operação oficial ao rodar a análise.
- O campo `Dias úteis modelo` é sobrescrito automaticamente com `AppState.du` antes da simulação.
- `MC melhor dia`, `LSM melhor dia` e `exercise_time` são truncados por segurança para nunca exceder o DU oficial.
- O PDF também recebeu a mesma defesa de auditoria.

## Regra institucional
Se a operação tem 20 DU, a Americana nunca pode recomendar ou exibir DU 21, DU 22 etc. O vencimento operacional máximo é sempre `DU modelo`.
