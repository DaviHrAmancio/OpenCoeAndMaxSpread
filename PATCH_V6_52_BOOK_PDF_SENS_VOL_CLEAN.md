# PATCH v6.52 — Book institucional + sensibilidade Spread x Vol limpa

## Correções implementadas

1. **PDF COE Mesa refeito como book institucional**
   - Sumário executivo.
   - Capítulo por aba do app: Configuração Geral, Configuração Derivativo, Fronteira, Monte Carlo, LSM Temporal, Americana, Projeções, Payoff, Sensibilidade, Lagrange, Backtesting, Análise Quant e Glossário.
   - Exportação robusta quando MC/LSM/Americana/Backtesting ainda não tiverem sido executados.
   - Regra VNP/lote explicitada dentro do book.
   - Veredito bloqueia estrutura quando VNP/orçamento não fecha.

2. **Linha rosa em Spread viável x Volatilidade mantida, mas corrigida visualmente**
   - Agora é exibida como eixo secundário limpo.
   - Legenda: `alocação viável por lote (%)`.
   - Texto explicativo no gráfico e no PDF.
   - A linha representa a maior alocação derivativa possível respeitando lote de 100 e VNP.

3. **Sensibilidade recalculada por cenário**
   - Volatilidade, taxa e prazo recalculam spread e alocação viável usando a mesma engine de fronteira com VNP hard constraint.
   - Evita gráfico incoerente com dados antigos da simulação anterior.

4. **Resumo institucional atualizado**
   - Inclui nota do patch e mantém a regra de VNP como restrição dura.

## Arquivo principal alterado

- `ui/mesa_legacy_frame.py`

## Observação operacional

O PDF exportado continua dependendo do estado atual da simulação. Para um book completo, rode antes:

1. Configuração Geral
2. Configuração Derivativo
3. Otimizar + Monte Carlo + Sensibilidade
4. LSM / Americana / Backtesting quando aplicável
5. Resumo Executivo > Download PDF
