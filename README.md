# COE / POF — Gestor Profissional de Estruturas de Opções

Versão modularizada do arquivo original `coe_pof_pro_v1.py`.

## Diagnóstico da modularização

🔴 Problema grave do arquivo original: código monolítico de mais de 4.000 linhas, misturando UI, motores financeiros, cliente de dados, estado global, gráficos e PDF no mesmo arquivo. Isso torna manutenção, GitHub, revisão por IA e evolução do PDF muito mais difíceis.

Esta versão separa o projeto em módulos sem remover funcionalidades. A classe `AppMain` foi preservada quase integralmente em `ui/main_window.py` para reduzir risco de quebra.

## Estrutura

```
coe_pof_modularizado/
├── main.py
├── requirements.txt
├── config/
│   └── settings.py
├── core/
│   ├── financial_engine.py
│   ├── market_data.py
│   └── app_state.py
├── ui/
│   ├── theme.py
│   ├── helpers.py
│   └── main_window.py
├── reports/
│   ├── pdf_exporter.py
│   ├── chart_exporter.py
│   ├── report_models.py
│   └── report_sections.py
├── utils/
├── exports/
├── logs/
└── legacy/
    └── coe_pof_pro_v1.py
```

## Como executar

```bash
cd coe_pof_modularizado
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate  # Windows
pip install -r requirements.txt
python main.py
```

## Exportação PDF

A exportação PDF original foi preservada em:

```python
ui/main_window.py -> AppMain._exportar_pdf()
```

A pasta `reports/` já contém estrutura inicial para migrar essa exportação para um exportador institucional dedicado sem quebrar a interface atual.

## Próxima etapa recomendada

🟡 Fraco se parar aqui: a modularização já organiza o projeto, mas o PDF ainda está acoplado à UI.

Próxima etapa técnica correta:

1. Migrar `AppMain._exportar_pdf()` para `reports/pdf_exporter.py`.
2. Criar um objeto `ReportContext` com todos os dados do `AppState`.
3. Gerar gráficos em `reports/chart_exporter.py`.
4. Fazer o PDF institucional completo em seções independentes.

## Preservação

O arquivo original foi mantido em `legacy/coe_pof_pro_v1.py`.

## Exportacao PDF institucional

Na aba **Resumo Executivo**, agora existem duas exportacoes:

- **Exportar PDF**: gera o Relatorio Institucional Quantitativo Completo.
- **Manual PDF**: gera um PDF separado com manual operacional e glossario tecnico.

O exportador principal esta em:

`reports/pdf_exporter.py`

Classe principal:

`InstitutionalPDFExporter`

O arquivo usa o estado atual do sistema (`AppState`) e preserva o resumo textual no anexo auditavel do relatorio.

## V6.55 — Markov Macro no Open COE

Foi adicionada a aba **🧭 Markov Macro** exclusivamente ao **Open COE**.

Objetivo: criar uma camada quantitativa de regimes para cenários macroeconômicos/stress, com matriz de transição ponderada por recência. Assim, eventos recentes como guerra, stress político ou choque de mercado podem ser tratados como estado inicial de regime, sem contaminar o COE Mesa e sem substituir Monte Carlo/BS/LSM.

Arquivo principal do motor:

`core/markov_engine.py`

A aba permite forçar o estado D0 como **Stress macro / guerra**, **Risk-off**, **Neutro**, **Risk-on** ou **Euforia**, além do modo automático pelo último retorno histórico.
