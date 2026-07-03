# PATCH V6.57 - Regime Quant / Markov Stress auditado + PDF

Escopo cirurgico: patch restrito ao Regime Quant / Markov Stress no Open COE e sua exportacao para Resumo Executivo/PDF. COE Mesa, Black-Scholes, Monte Carlo, LSM, Americana, Curva de Vol, Backtesting e demais abas nao foram remodelados.

## Correcoes implementadas

1. **Spot sincronizado**
   - O cone Markov passa a usar a cotacao carregada do Open COE (`app.spot`), nao o `spot_inicio` historico da estrutura.
   - A aba mostra auditoria de sincronizacao: Spot Open COE / Spot Markov.

2. **Remocao da metrica tautologica**
   - `P(stress no caminho)` foi substituida por persistencia real de regime defensivo.
   - O calculo agora exclui D0, evitando 100% automatico quando o regime inicial ja e Stress.

3. **Metricas adicionadas no motor**
   - `avg_riskoff_or_stress_share`
   - `avg_riskoff_or_stress_days`
   - `prob_stress_after_d0`
   - `prob_riskoff_or_stress_after_d0`
   - `prob_riskoff_or_stress_final`
   - `transition_obs_by_state`
   - `transition_weight_by_state`
   - `price_by_final_state`
   - `final_states`

4. **Amostra por regime**
   - A tabela da matriz Markov agora mostra numero de transicoes e peso efetivo por estado de origem.

5. **P&L condicionado**
   - Quando houver pernas no Open COE, a aba calcula P&L medio, P5/P50/P95 e probabilidade de P&L negativo sobre a distribuicao Markov.
   - Tambem prepara P&L condicionado ao regime final para o PDF.

6. **Resumo Executivo**
   - O texto gerado na aba Resumo Executivo passa a incluir bloco dedicado ao Regime Quant / Markov Stress.
   - Inclui regime D0, spot sync, D-1/D-5/D-20/D-60, drawdown, volatilidade, persistencia defensiva, preco esperado, percentis e P&L.

7. **PDF institucional**
   - O relatorio PDF passa a incluir secao propria: `Regime Quant / Markov Stress`.
   - Inclui cards, matriz, amostra, tabela de preco condicionado por regime, P&L condicionado por regime e graficos.
   - O dashboard, diagnostico quantitativo, auditoria tecnica, manual e glossario tambem citam o Regime Quant.

## Arquivos alterados

- `core/markov_engine.py`
- `ui/main_window.py`
- `reports/pdf_exporter.py`
- `reports/report_sections.py`
- `PATCH_V6_57_MARKOV_AUDITORIA_PDF.md`

## Arquivos propositalmente nao alterados

- COE Mesa
- `core/mesa_engine.py`
- `ui/mesa_window.py`
- `ui/mesa_legacy_frame.py`
- Motor Black-Scholes
- Motor Monte Carlo original
- Motor LSM
- Americana
- Backtesting
- Curva de Vol / Lagrange, exceto citacao no PDF

## Validacao

- Compilacao sintatica: OK
- Motor Markov isolado: OK
- Exportador PDF headless com Regime Quant: OK
