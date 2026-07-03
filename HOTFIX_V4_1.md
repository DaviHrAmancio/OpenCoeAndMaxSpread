# HOTFIX v4.1 — correção de inicialização da interface

## Erro corrigido

A interface quebrava na inicialização com:

```txt
NameError: name 'ESTRUTURADOR_UI_NAME' is not defined
```

## Causa

O patch v4 adicionou a menção ao estruturador na UI usando o identificador `ESTRUTURADOR_UI_NAME`, mas a constante real do projeto é:

```python
STRUCTURER_NAME = "Davi Henrique de Souza Amâncio"
```

em `config/settings.py`.

## Correção

Substituído em `ui/main_window.py`:

```python
ESTRUTURADOR_UI_NAME
```

por:

```python
STRUCTURER_NAME
```

## Validação

- `python -m compileall` executado com sucesso.
- Nenhum erro de sintaxe detectado após o hotfix.
