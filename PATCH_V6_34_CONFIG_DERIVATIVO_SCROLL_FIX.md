# PATCH v6.34 — Configuração Derivativo: scroll e proporção corrigidos

## Correções

- Corrigido corte vertical dos labels/campos na aba **Configuração Derivativo** do COE Mesa.
- Removido `grid_propagate(False)` do painel esquerdo, que estava travando a altura do formulário e escondendo campos.
- Mantido o scroll da aba inteira, no mesmo padrão da aba **Configuração Geral**.
- Painel direito de payoff/gregas ganhou altura mínima fixa para não esmagar a visualização.
- A tela continua nascendo sem pernas configuradas.
- Nenhuma perna default é criada automaticamente.
- Otimização continua bloqueada quando não há pernas derivativas.

## Validação

Executado:

```bash
python -m compileall .
```

Resultado: sem erro de sintaxe.

Observação: o ambiente de geração não possui `customtkinter` instalado, então o teste de abertura real da UI deve ser feito no ambiente Windows do operador com os requisitos instalados.
