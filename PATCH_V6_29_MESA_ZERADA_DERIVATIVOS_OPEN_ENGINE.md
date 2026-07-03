# Patch v6.29 — Mesa zerada + derivativos estilo Open COE + auditoria UX/engine

## Alterações principais

- COE Mesa não cria mais straddle ATM automaticamente ao carregar dados.
- Aba Configuração Derivativo nasce vazia, com placeholder até o operador adicionar pernas.
- Botão “Criar Straddle ATM padrão” permanece como atalho manual, mas não é executado por default.
- Payoff da Mesa passa a usar a engine comum `FinancialEngine` para Black-Scholes e gregas.
- Gráfico de derivativos da Mesa passa a exibir Delta, Gamma, Theta, Vega e Rho.
- Fronteira, Monte Carlo, LSM e Americana deixam de criar pernas default silenciosamente; se não houver pernas, o sistema avisa.
- Stress test do LSM recebeu nota explícita: mostra P&L derivativo líquido, sem caixa/cap.

## Auditoria financeira

- VNP 100% preservado: rendimento do caixa precisa cobrir prêmio líquido positivo + fee/spread.
- Para estruturas com crédito líquido ou vendas, o sistema não força alocação por prêmio e exibe alerta de margem/risco.
- P&L negativo em stress ou LSM pode ser correto quando representa somente o derivativo líquido após prêmio; o patch esclarece isso visualmente.
- Ganho de Americana negativo pode ser correto em opções compradas sem benefício de exercício antecipado: exercer antecipa intrínseco e perde valor de tempo. O sistema mantém a decisão CARREGAR quando LSM não supera carregar com robustez.

## Validação

Executado:

```bash
python -m compileall .
```

Sem erro de compilação.
