# PATCH v6.50 — Fronteira de Orçamento, PDF auditável e nomenclatura institucional

## Correções aplicadas

1. **Fronteira de Eficiência renomeada para Fronteira de Orçamento**
   - O gráfico não deve induzir que o ponto ótimo maximiza spread puro em D0.
   - O ponto marcado agora é descrito como **maior alocação derivativa viável mantendo VNP + fee reservado**.

2. **Spread econômico renomeado para Spread remanescente da mesa**
   - A curva pode ser decrescente porque cada aumento na alocação em derivativos consome orçamento via prêmio.
   - O spread máximo puro tende a estar em baixa alocação, mas a política operacional busca participação derivativa viável, não retenção máxima de spread.

3. **PDF institucional ajustado**
   - Sumário passa a refletir a aba corretamente: Fronteira de Orçamento.
   - Tabela executiva troca “Spread econômico mesa” por “Spread remanescente mesa”.
   - Glossário corrige o conceito de spread para evitar leitura comercial errada.
   - Capítulo de Fronteira inclui nota crítica explícita sobre curva decrescente.

4. **Gráficos ajustados**
   - Aba Fronteira: títulos e legenda de leitura corrigidos.
   - PDF: gráfico passa a indicar “Spread remanescente × % derivativo”.
   - Payoff institucional: gráfico de mesa passa a falar em spread remanescente.

## Auditoria conceitual

O comportamento decrescente da curva está coerente quando o eixo X representa aumento da alocação em derivativos. Mais derivativo = mais prêmio consumido = menor spread remanescente, salvo quando cap excedente compensa. O ótimo operacional não é o maior spread, mas a maior alocação que ainda respeita VNP, fee e orçamento.
