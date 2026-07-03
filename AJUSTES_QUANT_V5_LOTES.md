# Patch v5 — Alocação real por lotes e estruturas inteiras

## Correção principal

O sistema agora diferencia:

- Reserva derivativa orçada;
- Custo líquido de 1 estrutura completa;
- Lote padrão de opções;
- Quantidade máxima inteira de estruturas;
- Capital realmente alocado em derivativos;
- Sobra não executável;
- Sobra realocada ao caixa;
- Caixa prefixado ajustado.

## Regra operacional

`qty` em cada perna passa a representar **quantidade de lotes por estrutura**.

Com lote padrão 100:

```txt
custo_perna = prêmio_unitário × qty_lotes_por_estrutura × 100
custo_estrutura = soma das compras - soma das vendas
qtd_estruturas = floor(reserva_derivativo_orcada / custo_estrutura)
capital_derivativo_real = qtd_estruturas × custo_estrutura
sobra_derivativo = reserva_derivativo_orcada - capital_derivativo_real
caixa_ajustado = caixa_orcado + sobra_derivativo
payoff_total = payoff_unitário × qty_lotes × lote × qtd_estruturas
```

## Exemplo

Reserva: R$ 202

Call: R$ 0,50 × 100 = R$ 50
Put: R$ 0,41 × 100 = R$ 41

Custo de 1 estrutura = R$ 91

Quantidade máxima = floor(202 / 91) = 2

Capital real derivativo = R$ 182

Sobra = R$ 20

Sobra volta ao caixa.

## Alerta sobre venda

Se houver venda de opção, o sistema trata o prêmio como crédito, mas sinaliza que prêmio recebido não substitui cálculo de margem/garantia.
