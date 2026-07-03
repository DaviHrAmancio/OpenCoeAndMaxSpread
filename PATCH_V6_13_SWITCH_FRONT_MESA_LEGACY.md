# PATCH v6.13 — Alternância de front Open COE / COE Mesa sem nova janela

## Objetivo

Corrigir o comportamento do seletor superior de interface:

- `Open COE` mantém o front atual do aplicativo principal.
- `COE Mesa` alterna o front dentro da mesma janela.
- Não abre nova aba.
- Não abre nova janela/Toplevel.
- O front de COE Mesa passa a usar a interface legada do script `COE_Mesa_V1.6final.py` como base visual e operacional.

## Alterações

### 1. `ui/mesa_legacy_frame.py`

Criado módulo a partir do arquivo monolítico `COE_Mesa_V1.6final.py`, preservando a estrutura visual e operacional do script de mesa.

A alteração necessária foi transformar a antiga classe baseada em `ctk.CTk()` em um frame embutível:

- antes: criava janela própria;
- agora: cria `ctk.CTkFrame(parent)`.

Foram adicionados métodos:

- `show()`
- `hide()`

para permitir alternância dentro do AppMain.

### 2. `ui/main_window.py`

O seletor superior agora alterna entre dois fronts dentro do mesmo container:

- `_open_frame`: front Open COE atual;
- `_mesa_frame_ref`: front legado COE Mesa embutido.

A função `_select_interface()` não cria mais `MesaWindow`/Toplevel.

### 3. Correção de inicialização assíncrona CDI/feriados

O carregamento inicial de CDI e feriados B3 foi agendado com `self.after(...)` para iniciar depois do `mainloop`, evitando o erro:

```txt
RuntimeError: main thread is not in main loop
```

## Validação

Executado:

```bash
python -m compileall .
```

Resultado: compilação concluída sem erro de sintaxe.

## Observação

Os arquivos `core/mesa_engine.py` e `ui/mesa_window.py` da versão anterior permanecem no projeto, mas não são usados pelo seletor superior nesta versão. Foram mantidos para evitar remoção agressiva antes dos próximos patches.
