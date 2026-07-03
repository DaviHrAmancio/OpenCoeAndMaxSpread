# AJUSTES QUANT V6.2 — Americana focada em exercício e zeragem

## Diagnóstico
A v6.1 trouxe parâmetros de mesa completa antes da hora: dividend yield, slippage e custo fixo. Eles não são necessários para o objetivo principal descrito: projetar o preço do papel, avaliar exercício antecipado e zerar a exposição imediatamente.

## Correções
- Aba Americana mantida.
- Texto da aba ajustado para deixar explícito que a análise usa **exercício antecipado + zeragem imediata do subjacente**.
- Não depende de lâmina, book, volume, spread ou liquidez da série de opção.
- Não tenta precificar venda da opção no mercado secundário.
- Dividendos permanecem como input opcional com default `0.00`.
- Custo percentual opcional permanece com default `0.00`.
- Custo fixo opcional permanece com default `0.00`.
- Sincronização agora preserva custos zerados.
- Gráfico comparativo renomeado para `carregar vs exercer e zerar`.

## Interpretação operacional
A lógica da Americana considera:

- **Call comprada**: exerce, compra no strike e zera vendendo pelo preço projetado. P&L intrínseco = max(S_t - K, 0).
- **Put comprada**: exerce, vende no strike e zera recomprando pelo preço projetado. P&L intrínseco = max(K - S_t, 0).
- **Call vendida**: assignment adverso quando S_t > K.
- **Put vendida**: assignment adverso quando S_t < K.

Tudo é escalado por:

`lote padrão × quantidade de estruturas executáveis × lotes por perna`

## Limite explícito
Este motor responde: **pela projeção do papel, vale mais exercer/zerar antes ou carregar até vencimento?**

Ele não responde: **vale vender a opção na tela agora?**

Para isso seria necessário book/lâmina, bid/ask, volume, open interest e curva real de prêmio da opção.
