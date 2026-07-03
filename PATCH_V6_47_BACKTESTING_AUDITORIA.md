# PATCH v6.47 - Backtesting corrigido e auditoria PDF/resumo

## Escopo aplicado

Alteração deliberadamente restrita à aba de **Backtesting** da Mesa:

- O backtesting agora usa histórico longo de mercado (`period="10y"`) independente da janela operacional início-presente-vencimento.
- A janela operacional continua valendo para LSM/Americana/Monte Carlo, mas não limita o histórico do backtesting.
- O backtesting agora calcula P&L terminal com **pernas livres** da COE Mesa, não apenas straddle/strangle fixo.
- Mantida a lógica conceitual do arquivo de referência `COE_Mesa_V1.6final.py`: pré-cap, pós-cap, spread capturado, caixa e derivativo líquido.
- Quando não houver histórico suficiente ou não houver pernas, a aba mostra motivo diagnóstico, em vez de ficar com gráfico vazio genérico.

## Correção central

Antes, `self.retornos` podia ser sobrescrito pelo trecho temporal operacional da Mesa. Em operações recentes, isso deixava poucos retornos e fazia o backtesting nunca plotar.

Agora, `_calc_backtest()` força uma base própria de histórico longo para backtesting:

```python
hist, used_ticker, provider = self._download_yahoo_history_robust(ticker, period="10y")
```

## Observação

Nenhuma alteração foi feita nas funcionalidades originais do Open COE.
