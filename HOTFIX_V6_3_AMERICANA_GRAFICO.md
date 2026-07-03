# HOTFIX v6.3 — Americana Gráfico Operável

Correção aplicada na aba Americana:

- Corrigido erro `Erro Gráfico Americana: 'line'`.
- A causa era uso de `P["line"]` em gráficos, mas a paleta do tema não possuía a chave `line`.
- Substituído por fallback seguro: `P.get("line", P.get("border", P.get("muted", "#26324a")))`.
- A aba Americana permanece focada em exercício antecipado + zeragem imediata, sem depender de book, lâmina, volume, bid/ask ou liquidez.
- Dividendos, custo percentual e custo fixo continuam opcionais com default zero.

Objetivo operacional da aba Americana:

> Projetar, por Monte Carlo e LSM, se faz mais sentido exercer e zerar antes ou carregar a estrutura até o vencimento, usando o preço projetado do papel e os strikes das pernas cadastradas.
