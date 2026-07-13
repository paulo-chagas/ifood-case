---
title: Case Técnico Data Science - iFood
subtitle: Uma solução baseada em dados para otimizar a distribuição de cupons e ofertas aos clientes do iFood
author: Paulo Chagas Júnior
date: Julho de 2026
aspectratio: 169
colortheme: seahorse
fontsize: 9pt
header-includes:
  - \setbeamerfont{subtitle}{size=\small}
---

# Qual oferta enviar para cada cliente?

*Uma abordagem orientada por dados para o targeting de cupons, Case Técnico Data Science, iFood*

- Enviamos cupons e ofertas para milhares de clientes, mas nem todo cliente responde à mesma oferta da mesma forma.
- Hoje, tipo de oferta, canal e desconto variam muito entre os envios.
- **Pergunta de negócio:** dado o que já sabemos sobre um cliente, qual das nossas ofertas tem mais chance de funcionar para ele?

# Por trás do modelo: o que ele aprende

- **25 variáveis** descrevem cada decisão de envio, em 4 grupos:
    - **8 da oferta**: tipo, valor mínimo, desconto, duração, canais
    - **5 do perfil**: idade, gênero, limite de cartão, tempo de casa
    - **6 da jornada**: histórico de compras e do último envio recebido
    - **6 construídas**: razões (desconto vs. valor mínimo, valor mínimo vs. ticket do cliente) e propensão a marketing (taxa de visualização, taxa de sucesso em ofertas anteriores)
- **Alvo (`offer_success`)**:
    - bogo/discount: visualizou a oferta **e** completou a compra dentro do prazo
    - informational (sem tela de conclusão): visualizou **e** fez qualquer compra dentro do prazo de validade
- **Desempenho** (conjunto de teste, nunca visto pelo treino):
    - ROC-AUC de **0,81** (de 0 a 1), o modelo discrimina bem quem responde de quem não responde
    - ver a evidência de negócio disso dois slides à frente
- **O que mais pesa na decisão (SHAP)**:
    - o quanto o cliente **já é engajado** (uso de redes sociais, tempo de casa, taxa de sucesso em ofertas anteriores) pesa mais que qual oferta é enviada
    - dentro do que a oferta controla, só o **encaixe econômico** (desconto vs. ticket do cliente) tem efeito forte

# A solução: um ranking, não um veredito único

Com essas variáveis e esse desempenho, o modelo pontua, para cada cliente, as 10 ofertas do catálogo, o ranking completo de um cliente real do teste:

\scriptsize

| # | Oferta | Sucesso | Valor esperado |
|---|---|---|---|
| 1 | Discount, R$ 2 (mín. R$ 10) | 66% | **R$ 7,26** |
| 2 | Informational | 46% | R$ 6,03 |
| 3, *enviada (sucesso)* | Discount, R$ 3 (mín. R$ 7) | 60% | R$ 6,00 |
| 4 | Bogo, R$ 5 (mín. R$ 5) | 50% | R$ 4,00 |
| 5 | Discount, R$ 2 (mín. R$ 10) | 30% | R$ 3,27 |
| 6 | Informational | 23% | R$ 2,97 |
| 7 | Bogo, R$ 5 (mín. R$ 5) | 32% | R$ 2,59 |
| 8 | Bogo, R$ 10 (mín. R$ 10) | 46% | R$ 1,38 |
| 9 | Bogo, R$ 10 (mín. R$ 10) | 45% | R$ 1,36 |
| 10 | Discount, R$ 5 (mín. R$ 20) | 10% | R$ 0,76 |

\normalsize

- O modelo entrega uma **lista ordenada**, não uma escolha única, onde $\mathrm{Valor\ esperado} = P(\mathrm{sucesso}) \times (\mathrm{receita\ estimada} - \mathrm{custo\ do\ desconto})$.
- Essa lista serve tanto para recomendar a melhor oferta quanto para alimentar regras de negócio, como cotas mínimas por tipo.

# A recomendação funciona, e vale a lista inteira

::: columns
:::: {.column width="33%"}
![](charts/lift_chart.png){width=100%}
::::
:::: {.column width="33%"}
![](charts/top1_top20_chart.png){width=100%}
::::
:::: {.column width="33%"}
![](charts/quota_chart.png){width=100%}
::::
:::

- Ordenando os envios reais pela confiança do modelo, os 20% mais bem avaliados converteram **2,0x mais** que a média.
- Usando-o para escolher a oferta certa: de **R$ 4,38** hoje para **R$ 8,15** por contato (Top-1), ou **R$ 20,34** nos 20% mais promissores.
- **A lista inteira é útil, não só o topo:** bogo nunca vence por valor puro, mas o ranking dá a melhor oferta bogo de cada cliente. Preenchendo uma cota mínima (regra de negócio) sempre com essa opção, priorizando quem tem menos a perder, o **valor líquido médio projetado no conjunto de teste** cai pouco: **10% de cota preserva 99%**, **30% preserva 95%** do valor máximo (R$ 8,15, média do cenário Top-1, melhor oferta para todos).

# Recomendação e próximos passos

1. **Validar com um teste A/B controlado**, comparar a política atual contra a política orientada pelo modelo em uma amostra real de clientes, antes de qualquer mudança ampla.
2. **Expandir gradualmente** para a base completa, se o ganho for confirmado.
3. **Evoluir o modelo** com mais sinais (comportamento em tempo real, sazonalidade, novos canais).

**Objetivo final:** a oferta certa, para o cliente certo, no momento certo.
