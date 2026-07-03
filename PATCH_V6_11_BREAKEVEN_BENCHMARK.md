# Patch v6.11 — Break-even de benchmark com prêmio líquido incluído

## Diagnóstico

A regra temporal estava correta e foi preservada: BS, MC, payoff, caixa e comparativos continuam usando `data_inicio → data_vencimento`. A cotação carregada segue apenas informativa.

O problema corrigido estava no cálculo dos break-evens contra CDI/IPCA no resumo textual: o alvo do payoff intrínseco era calculado como:

```text
benchmark_reais - retorno_caixa
```

Isso subestimava o movimento necessário, porque ignorava o prêmio líquido real da estrutura. Para estrutura comprada, o prêmio é débito e precisa ser compensado pelo payoff no vencimento.

## Correção

A fórmula correta aplicada no patch é:

```text
alvo_intrinseco = benchmark_reais - retorno_caixa - premio_liquido_real
```

Como `premio_liquido_real` é negativo em estrutura comprada, o alvo aumenta corretamente.

## Arquivos alterados

- `core/app_state.py`
  - adiciona `intrinsic_payoff()`;
  - adiciona `benchmark_breakevens()`;
  - centraliza a lógica correta de break-even contra benchmark.

- `ui/main_window.py`
  - substitui cálculo local duplicado por chamada ao `AppState`;
  - corrige `alvo_cdi` e `alvo_ipca` para incluir prêmio líquido.

- `reports/pdf_exporter.py`
  - adiciona tabela de break-even CDI/IPCA no PDF institucional;
  - melhora redação sem alterar a lógica temporal;
  - separa carrego inicial, prêmio líquido e payoff terminal.

- `tools/audit_patch_v6_11_breakeven.py`
  - script determinístico de auditoria, sem internet, usando o caso PRIO3/Straddle.

## Como validar

```bash
python tools/audit_patch_v6_11_breakeven.py
python -m compileall .
```

## O que não foi alterado

- Não altera S0.
- Não altera DU/T.
- Não altera regra temporal.
- Não altera Black-Scholes.
- Não altera Monte Carlo.
- Não altera LSM/Americana.
- Não altera premissas de cotação carregada.

Este patch corrige apenas a leitura matemática dos break-evens contra benchmark e melhora a comunicação no PDF.
