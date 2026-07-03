# PATCH V6.58 — Correções pós-auditoria Markov Engine

Escopo cirúrgico: todas as alterações estão restritas a `core/markov_engine.py`.
Nenhum outro módulo foi tocado.

## Correções aplicadas

### 1. `_rolling_std` — loop Python → numpy vetorizado
- Implementação anterior: `for i in range(window-1, len(x))` — O(n·w).
- Nova implementação: cumsum de x e x² para variância em janela deslizante — O(n).
- ddof=1 preservado. Guard `max(var, 0)` para erros numéricos de ponto flutuante.

### 2. `_rolling_max` — loop Python → deque O(n)
- Implementação anterior: `for i in range(window-1, len(x))` — O(n·w).
- Nova implementação: deque monotônica decrescente de índices — O(n).
- Resultado idêntico ao anterior para toda série finita.

### 3. Limiar de euforia: constante `-0.01` → percentil dinâmico
- `dd20 > -0.01` era calibrado implicitamente para ativos de baixa volatilidade.
- Substituído por `dd20 >= _safe_pctile(dd20, 70)` — adapta-se à volatilidade
  intrínseca do papel, evitando subclassificação de euforia em PETR4/VALE3/etc.

### 4. Floor de preço: step-level 2% → floor absoluto proporcional a S0
- `price *= max(0.02, 1.0 + ret)` permitia derivação irreal em stress prolongado.
- Substituído por `price_floor_abs = s0 * 0.005` aplicado como
  `price = max(price_floor_abs, price * (1.0 + ret))`.
- O preço nunca cai abaixo de 0.5% de S0 em nenhum passo, sem alterar a
  distribuição em cenários normais.

### 5. `path_store`: primeiros N caminhos → amostra aleatória
- `path_store` antes capturava os primeiros `min(n_sims, 10_000)` caminhos.
- Com n_sims > 10k, o cone usava apenas os primeiros caminhos (todos partindo
  do mesmo estado inicial), introduzindo viés.
- Substituído por `rng.choice(n_sims, size=10_000, replace=False)` antes do loop.

### 6. Documentação de `horizon_probs` vs `final_state_probs_sim`
- Adicionado comentário inline no dict de retorno explicando que `horizon_probs`
  é analítico (matrix_power, determinístico) e pode divergir levemente de
  `final_state_probs_sim` (Monte Carlo, estocástico).

## Arquivos alterados
- `core/markov_engine.py`

## Arquivos propositalmente não alterados
- Todos os demais módulos (ui/, reports/, core/financial_engine.py, etc.)

## Validação
- Compilação: OK
- Smoke test série sintética neutro: OK
- Smoke test série alta vol (euforia): OK
- `horizon_probs.sum()` = 1.0: OK
