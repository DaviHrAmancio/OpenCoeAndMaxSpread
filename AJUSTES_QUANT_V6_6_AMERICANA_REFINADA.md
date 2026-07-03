# AJUSTES QUANT V6.6 — Americana refinada para leitura institucional

## Correções aplicadas

1. Interface da aba Americana
   - Aumentada a largura mínima do painel esquerdo.
   - Cards de decisão agora aceitam quebra de linha (`wraplength`).
   - Removido corte forçado do texto do sinal operacional.
   - Tabela por perna teve colunas ampliadas para evitar truncamento.

2. Dashboard do PDF
   - Adicionados cards de leitura Americana:
     - Decisão Americana.
     - Melhor dia LSM.
     - Probabilidade de exercício antes do vencimento.
     - Gatilho agregado por perna.

3. Probabilidades separadas
   - `Prob. antes do venc.`
   - `Prob. no vencimento`

4. PDF institucional
   - Seção Americana mantida no sumário.
   - Tabela operacional ampliada.
   - Gráficos da Americana divididos em duas páginas:
     - MC + exercício por dia.
     - Distribuição LSM + carregar vs janela MC vs LSM.

5. Validação
   - Compilação Python OK.
   - Exportação PDF testada em modo headless com estrutura straddle comprada.

## Observação

A aba Americana continua sem depender de book, lâmina, volume ou liquidez. Ela responde apenas à pergunta operacional: pela projeção do papel, carregar até o vencimento ou exercer e zerar antes.
