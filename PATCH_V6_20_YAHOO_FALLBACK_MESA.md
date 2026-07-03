# Patch v6.20 — COE Mesa Yahoo Finance robusto

Correções:

- O COE Mesa deixou de depender apenas de `yfinance.download()` para carregar histórico.
- Adicionado fallback direto para o endpoint `query1.finance.yahoo.com/v8/finance/chart`.
- Normalização defensiva de ticker:
  - remove `$` caso venha de mensagem/erro do Yahoo;
  - tenta ticker original;
  - tenta `.SA` para ativos B3;
  - mantém fallback sem `.SA` quando aplicável.
- Corrigido bug de callback Tkinter:
  - `NameError: cannot access free variable 'e'`.
- A lógica financeira não foi alterada.
- O patch atua apenas no abastecimento de dados do COE Mesa via Yahoo e na segurança do tratamento de erro.

Validação:

```bash
python -m compileall .
```
