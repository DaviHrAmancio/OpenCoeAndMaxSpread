# Patch v6.23 — UX / Visualização COE Mesa

## Diagnóstico
A lógica financeira já estava mais coerente depois do v6.22, mas as abas da Mesa estavam ruins para operação:

- gráficos muito espremidos;
- eixos financeiros ilegíveis;
- P&L em escala solta;
- LSM e Americana sem nota operacional clara;
- fronteira dava leitura ambígua entre spread máximo e maior derivativo viável;
- cards de KPI com valores pouco humanos.

## Correções aplicadas

### Fronteira de Eficiência
- Redesenho dos três gráficos principais.
- Nota explícita: o ponto amarelo é o maior derivativo viável mantendo VNP + fee/spread.
- Eixos financeiros formatados em R$ mil / R$ milhões.
- Comparação mais clara entre custo dos prêmios, payoff/cap e spread sobre capital.

### LSM Temporal
- MC Paths agora usa dois painéis grandes: caminhos + distribuição terminal.
- P&L Curvas agora separa curva de vencimento, P&L por perna e stress test.
- Distribuição reorganizada em quatro painéis legíveis.
- Gregas mantidas, mas com escala e títulos melhores.
- KPIs usam formato humano: R$ k/M e sinal positivo/negativo.

### Americana
- Redesenho em quatro painéis: caminhos, exercício por dia, dia ótimo e comparação carregar/MC/LSM.
- Nota operacional sobre decisão: carregar vs monitorar.
- Eixos em R$ k/M.

## O que não foi alterado
- Engine financeira.
- Monte Carlo.
- LSM.
- Americana.
- Regra temporal.
- Open COE.
- PDF institucional.

## Validação
- `python -m compileall .` executado com sucesso.
