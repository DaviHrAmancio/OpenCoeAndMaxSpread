# Patch v6.16 — Hotfix LSM/Americana no COE Mesa

## Diagnóstico
O patch v6.15 adicionou as chamadas das abas `LSM Temporal` e `Americana` no `COEMesaLegacyFrame`, mas os métodos `_aba_lsm_temporal()` e `_aba_americana_temporal()` não estavam presentes na classe. Ao clicar em COE Mesa, o app quebrava com:

```txt
AttributeError: 'COEMesaLegacyFrame' object has no attribute '_aba_lsm_temporal'
```

## Correção
Adicionados ao `ui/mesa_legacy_frame.py`:

- `_aba_lsm_temporal()`
- `_sync_lsm_temporal_from_mesa()`
- `_mesa_lsm_inputs()`
- `_run_lsm_temporal()`
- `_plot_lsm_temporal()`
- `_aba_americana_temporal()`
- `_run_americana_temporal()`
- `_plot_americana_temporal()`

## Regra técnica
As novas abas usam a engine comum:

- `FinancialEngine.monte_carlo()`
- `FinancialEngine.lsm_american_option()`
- `FinancialEngine.americana_zeragem_summary()`

O front legado do COE Mesa apenas coleta inputs e renderiza os resultados.

## Validação
Executado:

```bash
python -m compileall .
```

Resultado: compilação sem erro.
