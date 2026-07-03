# Patch v6.17 — LSM/Americana com datas operacionais e Yahoo Finance

## O que foi alterado

- A aba **LSM Temporal** do COE Mesa agora possui campos explícitos de:
  - ticker Yahoo;
  - data de início da formação do COE;
  - data presente;
  - data de vencimento;
  - S0 de formação;
  - spot presente;
  - DU passado;
  - DU futuro.

- O botão **Abastecer S0/Spot via Yahoo** busca:
  - fechamento em ou antes da data de início para preencher S0 de formação;
  - fechamento em ou antes da data presente para preencher spot presente.

- A data presente começa como a data atual do sistema.
- A data de início começa 30 dias antes da data atual, para evitar o cenário sem sentido de DU passado igual a zero.
- O vencimento começa pelo vencimento do título selecionado, quando existir; caso contrário, usa o prazo do COE convertido para calendário aproximado.
- A Americana usa exatamente os mesmos inputs da aba LSM Temporal.
- Ao clicar em **Usar prazo do título**, o vencimento do LSM também é sincronizado.

## O que não foi alterado

- Open COE não foi mexido.
- PDF não foi mexido.
- Regra temporal do Open COE não foi mexida.
- Engine comum segue sendo `core.financial_engine.FinancialEngine`.
