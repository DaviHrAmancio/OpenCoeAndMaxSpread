# Patch v6.19 — Auditoria COE Mesa: Fronteira, MC comum, LSM/Americana

## Diagnóstico

O COE Mesa estava abrindo e executando, mas a leitura da fronteira estava economicamente errada para a finalidade de mesa:

- a função objetivo anterior usava quase só excedente acima do cap;
- quando o cap não era atingido, o spread esperado aparecia zerado;
- com todos os pontos em zero, a escolha operacional caía na menor alocação possível em derivativos;
- isso gerava um produto artificialmente pobre, mesmo havendo orçamento para comprar mais derivativos mantendo VNP e spread-alvo.

## Correção

A fronteira agora separa corretamente:

1. **fee/spread-alvo da operação**, vindo de `spread_fee_var`;
2. **prêmio real dos derivativos**, vindo do preço manual ou Black-Scholes pela engine comum;
3. **rendimento do caixa**, vindo da taxa do título/caixa;
4. **margem estrutural**, quando o caixa cobre prêmio + fee com sobra;
5. **excedente esperado de cap**, quando houver.

A regra de viabilidade passou a ser:

```text
rend_caixa >= prêmio_real_derivativos + fee_spread_alvo
```

A alocação operacional marcada como ótima passou a ser a **maior alocação viável em derivativos**, porque a mesa quer preservar VNP e spread, mas entregar o máximo de participação/payoff possível ao cliente.

## LSM / Americana

- LSM e Americana continuam usando a engine comum `FinancialEngine`.
- O ticker usado é o ticker único da aba Configuração.
- As datas permanecem separadas:
  - data de início: S0 da formação;
  - data presente: spot atual;
  - vencimento: horizonte final.
- A projeção econômica de LSM/Americana roda do presente ao vencimento.
- O trecho início→presente fica preservado apenas para auditoria temporal no gráfico.
- A escala dos pares passa a vir da alocação ótima operacional da fronteira, evitando divergência entre gráfico, MC e LSM.

## Ajuste visual

O gráfico temporal do LSM recebeu escala robusta por percentis para impedir que um caminho extremo de Monte Carlo destrua a leitura visual do painel.

## Arquivos alterados

- `ui/mesa_legacy_frame.py`

## Validação

Executado:

```bash
python -m compileall .
```

Sem erro de compilação.
