# COE/POF v3.1 — revisão técnica e correções

## Escopo

Correções aplicadas ao fluxo **Open COE**, iniciado por `main.py` e implementado em `ui/main_window.py`, `core/financial_engine.py`, `core/market_data.py` e `core/app_state.py`.

## Diagnóstico

### Bug 1 — pipeline em duplicidade

**Causa raiz confirmada:**

1. CDI/IPCA era carregado no startup e voltava a ser solicitado em ações posteriores da configuração/resumo.
2. `_run_mc()` chamava `FinancialEngine.monte_carlo()` e, na sequência, `lagrange_from_mc_full()` gerava um segundo Monte Carlo internamente com os mesmos inputs.
3. Não havia identidade de evento nem contador capaz de distinguir uma execução legítima de uma chamada duplicada.

**Correção:**

- uma única carga inicial de mercado;
- cache em memória com TTL de 20 minutos;
- lock por benchmark e bloqueio de carga concorrente;
- Lagrange recebe e reutiliza `paths` já produzidos pelo MC;
- `ExecutionCounter` falha se `monte_carlo` for chamado mais de uma vez no mesmo `execution_id`;
- `DuplicateEventGuard` bloqueia callback idêntico repetido em janela curta.

### Bug 2 — seed sem isolamento

**Causa raiz:** uso do RNG global (`np.random.seed` + `np.random.standard_normal`). O resultado fica vulnerável ao consumo do estado global por outra chamada, thread ou etapa duplicada.

**Correção:** cada chamada cria `np.random.default_rng(seed)` e usa apenas esse gerador local. A UI também registra fingerprint SHA-256 dos preços finais para a mesma tupla de inputs e lança erro caso haja divergência.

### Bug 3 — dependência Lagrange → MC invisível

**Correção escolhida:** fluxo manual explícito. A aba Curva de Vol mostra banner amarelo permanente até haver calibração:

> Rode o Monte Carlo primeiro para calibrar a curva.

Após o MC, o mesmo banner muda para verde e confirma que a curva foi calibrada.

### Bug 4 — P90 de S0=15,86

**Causa raiz confirmada:** a validação calculava `abs(log(Pq/S0))/(sigma*sqrt(T))` e comparava com 1,28. Isso mede distância em relação a zero, mas o log-preço do GBM tem média `(mu - 0.5*sigma²)T`. O drift era incorporado indevidamente à distância, inflando especialmente o P90.

A fórmula corrigida é:

`zq = [log(Pq/S0) - (mu - 0.5*sigma²)T] / [sigma*sqrt(T)]`

O preço nominal `S0` cancela nessa métrica. Portanto, mantendo os mesmos parâmetros relativos e a mesma seed, S0=15,86 e S0=55,71 devem produzir as mesmas distâncias padronizadas. O erro não era “ativo barato”, nem evidência suficiente de outlier EWMA. Também não foi necessário alargar cegamente a tolerância.

A tolerância agora usa o erro amostral do quantil: `max(0.08, 3 × SE_quantile)`.

## CDI/IPCA

- CDI obrigatório: série BCB SGS 4389.
- IPCA obrigatório: séries 433 (mensal) e 13522 (12 meses).
- nenhum fallback numérico é usado no fluxo Open COE;
- falha de rede bloqueia os cálculos e mostra erro visível;
- cache apenas em memória, TTL 20 minutos, reiniciado a cada processo/sessão;
- falhas são cacheadas por 30 segundos para impedir tempestade de retries.

## Testes adicionados

Arquivo: `tests/test_regressions.py`

1. mesma seed/inputs gera arrays bit a bit idênticos;
2. MC não consome o RNG global do NumPy;
3. Lagrange reutiliza os mesmos caminhos sem segundo MC;
4. contador acusa segunda chamada no mesmo evento;
5. coerência é invariável à escala de S0 e centralizada pelo drift;
6. cache evita chamadas HTTP repetidas;
7. falha do CDI gera erro obrigatório, sem fallback.

## Limitação do ambiente de validação

O ambiente de execução usado para esta revisão não possui `customtkinter` instalado e não consegue resolver DNS externo. Por isso, `python main.py` não pôde abrir a GUI nem consultar o BCB ao vivo neste container. A suíte headless foi executada integralmente; a consulta oficial da série 4389 foi verificada separadamente.

Para validar no ambiente do aplicativo:

```bash
pip install -r requirements.txt
python main.py
```

Para uma verificação headless com BCB ao vivo:

```bash
python tools/verify_v3_1_patch.py
```
