# Patch v6.54 — correção array truth / sensibilidade

Correções aplicadas:

1. Corrigido `ValueError: The truth value of an array with more than one element is ambiguous` na aba Sensibilidade.
2. Substituídas validações do tipo `array or []` por checagem segura via `np.asarray(...).size`.
3. Ajustadas leituras auxiliares de arrays em MC/PDF para evitar o mesmo erro quando atributos NumPy já estiverem populados.
4. Mantidas as alterações anteriores de PDF institucional, Lagrange e Backtesting.

Teste estático executado:

```bash
python -m py_compile ui/mesa_legacy_frame.py
```

Resultado: sem erro de sintaxe.
