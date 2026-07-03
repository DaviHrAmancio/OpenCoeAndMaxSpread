# Patch v6.28 — Configuração Derivativo Mesa no padrão visual Open COE

## Diagnóstico
A aba Configuração Derivativo do COE Mesa estava funcional, mas visualmente inferior à aba Estrutura POF do Open COE. O problema era UX: tabela branca de ttk, payoff escondido abaixo do fold, gráfico pequeno e sem a mesma hierarquia de payoff + gregas.

## Correções
- Refeito layout da aba Configuração Derivativo em duas colunas:
  - editor lateral de pernas;
  - painel grande de payoff e gregas.
- Tabela de pernas estilizada em tema escuro (`Mesa.Treeview`).
- Payoff redesenhado no padrão Open COE:
  - curva de payoff no vencimento;
  - P&L BS atual;
  - marcação de spot e strikes;
  - áreas de lucro/prejuízo;
  - Delta, Gamma e Theta da estrutura.
- Mantidas as pernas livres: Call/Put, Compra/Venda, Strike, Quantidade, Prêmio e Volatilidade.
- Mantidas as regras de Mesa: fronteira usa a estrutura configurada para calcular custo, payoff, cap, VNP e alocação máxima viável.

## Auditoria
- `python -m compileall .` executado sem erro.
- A correção é visual/organizacional; não altera a lógica principal de fronteira, MC, LSM, Americana ou PDF.
