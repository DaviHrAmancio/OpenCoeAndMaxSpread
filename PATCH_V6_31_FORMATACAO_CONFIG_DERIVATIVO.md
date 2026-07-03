# Patch v6.31 — Formatação da Configuração Derivativo

Correções aplicadas:

- Reorganização da aba **Configuração Derivativo** do COE Mesa.
- Remoção do scroll interno quebrado no painel esquerdo.
- Painel lateral agora fica fixo, compacto e legível.
- Payoff/gregas permanecem no painel direito, no padrão visual do Open COE.
- Tela continua nascendo sem pernas configuradas.
- Nenhuma estrutura default é criada silenciosamente.
- Otimização continua bloqueada até o operador montar ao menos uma perna.
- Mantida a regra de VNP 100%: rendimento do caixa precisa cobrir prêmio líquido positivo + fee/spread.

Validação:

```bash
python -m compileall .
```
