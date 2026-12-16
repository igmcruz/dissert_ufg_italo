# Fórmulas e Resultados — Dissertação v10

**Trabalho:** Machine Learning na Previsão do Desempenho Econômico-Financeiro: evidências de modelos de Gradient Boosting em empresas não financeiras da B3
**Autor:** Ítalo Guilherme Maurício Cruz · **Orientador:** Prof. Dr. Moisés Ferreira da Cunha

Todas as fórmulas abaixo estão implementadas em `src/v10/pipeline_v10.py`, e todos os números vêm das tabelas de `resultados_v10/tabelas/` (relatório automático em `resultados_v10/RESULTADOS_V10.md`). A Parte C registra, para comparação, as fórmulas e os resultados da versão de qualificação (v9).

**Notação:** *i* = empresa (CNPJ); *t* = exercício; AT = ativo total; PL = patrimônio líquido; LL = lucro líquido; LB = lucro bruto; REC = receita líquida; EECX = caixa e equivalentes; EST = estoques; PC = passivo circulante; DTB = dívida total bruta; FCL = fluxo de caixa livre; CAPEX = investimento em imobilizado e intangível. Valores em R$ mil.

---

## Sumário

- **Parte A — Fórmulas**
  - [A1. Construção da base](#a1-construção-da-base)
  - [A2. Variáveis dependentes](#a2-variáveis-dependentes)
  - [A3. Variáveis preditoras](#a3-variáveis-preditoras)
  - [A4. Pré-processamento](#a4-pré-processamento)
  - [A5. Validação temporal](#a5-validação-temporal)
  - [A6. Modelos](#a6-modelos)
  - [A7. Otimização de hiperparâmetros](#a7-otimização-de-hiperparâmetros)
  - [A8. Métricas de avaliação](#a8-métricas-de-avaliação)
  - [A9. Testes de diferença de perdas](#a9-testes-de-diferença-de-perdas)
  - [A10. OLS em painel](#a10-ols-em-painel)
  - [A11. SHAP](#a11-shap)
  - [A12. Análise causal exploratória (DoWhy)](#a12-análise-causal-exploratória-dowhy)
- **Parte B — Resultados**
  - [B1. Amostra](#b1-amostra) · [B2. Descritivas](#b2-estatística-descritiva) · [B3. Desempenho (QP1)](#b3-desempenho-preditivo-qp1) · [B4. Testes](#b4-testes-de-diferença-de-perdas) · [B5. Condições](#b5-condições-de-fronteira) · [B6. Sensibilidade](#b6-sensibilidade-a-valores-extremos) · [B7. Grupos](#b7-financeiras--não-financeiras) · [B8. Variável da v9](#b8-variável-dependente-da-v9-com-dados-novos) · [B9. Painel](#b9-ols-em-painel) · [B10. SHAP (QP2)](#b10-shap-qp2) · [B11. DoWhy (QP3)](#b11-dowhy-qp3) · [B12. Hipóteses](#b12-síntese-das-hipóteses)
- **Parte C — Versão de qualificação (v9)**

---

# PARTE A — FÓRMULAS

## A1. Construção da base

**Consolidação por emissor.** As classes de ações (ON, PN, *units*) de um mesmo CNPJ compartilham as demonstrações; para cada variável *X*:

$$X_{i,t} = \text{primeiro valor não ausente de } X \text{ entre as classes do CNPJ } i \text{ no ano } t$$

**Correções de escala:**

$$CAPEX_{i,t} = \frac{CAPEX^{(R\$)}_{i,t}}{1000} \qquad REC_{i,2010} = \frac{REC^{(R\$)}_{i,2010}}{1000}$$

(a receita de 2010 foi convertida porque a mediana de $REC_{2010}/REC_{2011}$ era 900,6, indicando escala em reais).

**Fluxo de caixa operacional** (derivado da definição de FCL da base):

$$FCO_{i,t} = FCL_{i,t} + CAPEX_{i,t}$$

**Defasagens e avanços** (painel completo empresa × ano 2010–2025):

$$X^{lag}_{i,t} = X_{i,t-1} \qquad X^{lead}_{i,t} = X_{i,t+1}$$

**Filtros:** $AT_{i,t}$ e $LL_{i,t}$ disponíveis; setor ∉ {Finanças e Seguros, Fundos}; $AT_{i,t} \geq 10.000$ (R\$ 10 milhões); $AT_{i,t-1}$ e $LL_{i,t-1}$ disponíveis; $2011 \leq t \leq 2024$.

**Segmento de listagem:** NM = Novo Mercado; N2 = Nível 2 e Bovespa Mais Nível 2; N1 = Nível 1; Tradicional; Outros (Balcão, Bovespa Mais, BDR, sem informação). $GovAlta_i = 1$ se NM ou N2.

## A2. Variáveis dependentes

$$\Delta LL/AT_{i,t+1} = \frac{LL_{i,t+1} - LL_{i,t}}{AT_{i,t}}$$

$$\Delta EBITDA/AT_{i,t+1} = \frac{EBITDA_{i,t+1} - EBITDA_{i,t}}{AT_{i,t}}$$

$$FCL/AT_{i,t+1} = \frac{FCL_{i,t+1}}{AT_{i,t}}$$

Variável da v9, mantida apenas para comparação:

$$\Delta LL\%_{i,t+1} = \frac{LL_{i,t+1} - LL_{i,t}}{\left|LL_{i,t}\right|}$$

Em todas, $AT_{i,t} \leq 0$ gera valor ausente, e valores infinitos são convertidos em ausentes.

## A3. Variáveis preditoras

Notação: $\text{pos}(x) = x$ se $x > 0$; ausente caso contrário.

| # | Variável | Fórmula |
|---|---|---|
| 1 | ROA | $LL_t / \text{pos}(AT_t)$ |
| 2 | ROE | $LL_t / \text{pos}(PL_t)$ |
| 3 | EBITDA/AT | $EBITDA_t / \text{pos}(AT_t)$ |
| 4 | LB/AT | $LB_t / \text{pos}(AT_t)$ |
| 5 | Margem líquida | $LL_t / \text{pos}(REC_t)$ |
| 6 | Margem EBITDA | $EBITDA_t / \text{pos}(REC_t)$ |
| 7 | Giro do ativo | $REC_t / \text{pos}(AT_t)$ |
| 8 | Liquidez imediata | $EECX_t / \text{pos}(PC_t)$ |
| 9 | Estoques/AT | $EST_t / \text{pos}(AT_t)$ |
| 10 | Endividamento | $DTB_t / \text{pos}(AT_t)$ |
| 11 | Dívida/PL | $DTB_t / \text{pos}(PL_t)$ |
| 12 | Caixa/AT | $EECX_t / \text{pos}(AT_t)$ |
| 13 | FCL/AT | $FCL_t / \text{pos}(AT_t)$ |
| 14 | FCO/AT | $FCO_t / \text{pos}(AT_t)$ |
| 15 | *Accruals*/AT | $(LL_t - FCO_t) / \text{pos}(AT_t)$ |
| 16 | Capex/AT | $CAPEX_t / \text{pos}(AT_t)$ |
| 17 | Variação da receita | $(REC_t - REC_{t-1}) / \left\|REC_{t-1}\right\|$ |
| 18 | ΔLL/AT de *t* | $(LL_t - LL_{t-1}) / \text{pos}(AT_{t-1})$ |
| 19 | ΔEBITDA/AT de *t* | $(EBITDA_t - EBITDA_{t-1}) / \text{pos}(AT_{t-1})$ |
| 20 | Tamanho | $\ln(AT_t)$ |
| 21 | Prejuízo | $\mathbb{1}[LL_t < 0]$ |

Identidade usada no painel (especificação 2): $ROA_t = FCO/AT_t + Accruals/AT_t$.
Além dos 21 preditores, os modelos recebem *dummies* de setor (Economatica) e de segmento de listagem (categoria de referência omitida).

## A4. Pré-processamento

Todas as transformações são ajustadas **somente no treino** da rodada *k* e aplicadas ao teste da mesma rodada.

**Winsorização por setor** (cenário principal: $p_{inf} = 0{,}01$, $p_{sup} = 0{,}99$), para cada variável contínua *X* e setor *s*:

$$L_{X,s} = Q_{p_{inf}}\left(X \mid \text{treino}, s\right) \qquad U_{X,s} = Q_{p_{sup}}\left(X \mid \text{treino}, s\right)$$

$$\tilde{X}_{i,t} = \min\left(\max\left(X_{i,t},\, L_{X,s(i)}\right),\, U_{X,s(i)}\right)$$

Se o setor tem menos de 30 observações no treino, usam-se os quantis do treino completo. A variável dependente também é winsorizada (treino e teste) com os limites do treino.

**Cenários de sensibilidade:** (i) *sem tratamento*: sem winsorização; (ii) *v9*: winsorização com $p = (0{,}05;\,0{,}95)$ seguida da exclusão por IQR na variável dependente:

$$IQR = Q_{0,75}(y^{treino}) - Q_{0,25}(y^{treino}) \qquad \text{manter se } Q_{0,25} - 1{,}5\,IQR \leq y \leq Q_{0,75} + 1{,}5\,IQR$$

**Imputação:** $X_{i,t} \leftarrow \text{mediana}(X^{treino})$ quando ausente.

**RobustScaler:**

$$z_{i,t} = \frac{X_{i,t} - \text{mediana}(X^{treino})}{Q_{0,75}(X^{treino}) - Q_{0,25}(X^{treino})}$$

**Seleção por VIF (apenas OLS):** repetir enquanto $\max_j VIF_j > 5$, removendo a variável de maior VIF:

$$VIF_j = \frac{1}{1 - R^2_j}$$

em que $R^2_j$ é o R² da regressão de $X_j$ sobre os demais preditores contínuos (com constante).

## A5. Validação temporal

Janela expansiva com origem móvel, com $T \in \{2016, \dots, 2024\}$ (9 rodadas; mínimo de 5 anos de treino):

$$\text{Treino}_k = \{(i,t) : 2011 \leq t \leq T_k - 1\} \qquad \text{Teste}_k = \{(i,t) : t = T_k\}$$

A variável dependente do teste refere-se a $T_k + 1$ (anos previstos de 2017 a 2025).
**Validação interna (otimização):** dentro do treino, o último ano ($T_k - 1$) é a validação, e os anos anteriores são o sub-treino.

## A6. Modelos

**Naïve:**

$$\hat{y}^{Naïve}_{i,t+1} = \begin{cases} 0 & \text{para } \Delta LL/AT \text{ e } \Delta EBITDA/AT \text{ (passeio aleatório no nível)} \\ FCL_{i,t}/AT_{i,t} & \text{para } FCL/AT \end{cases}$$

(no cenário winsorizado, a previsão do FCL/AT é limitada ao intervalo $[\min y^{treino}, \max y^{treino}]$; ausente → média do treino).

**Média histórica:**

$$\hat{y}^{MH}_{i,t+1} = \frac{1}{|\mathcal{T}_i|}\sum_{\tau \in \mathcal{T}_i} y_{i,\tau+1}, \qquad \mathcal{T}_i = \{\tau \in \text{treino}_k : \text{empresa } i\}$$

e, para empresas sem histórico, $\hat{y} = \bar{y}^{treino}$.

**OLS (baseline):**

$$y_{i,t+1} = \beta_0 + \sum_{j \in \mathcal{V}} \beta_j z_{j,i,t} + \gamma\, Prejuizo_{i,t} + \sum_{s} \delta_s D^{setor}_{s,i} + \sum_{g} \theta_g D^{seg}_{g,i} + \varepsilon_{i,t+1}$$

com $\mathcal{V}$ = preditores contínuos selecionados pelo VIF, estimado por mínimos quadrados: $\hat{\beta} = (X'X)^{-1}X'y$.

**Random Forest:** média de *B* árvores de regressão treinadas em amostras *bootstrap*, com subconjunto aleatório de preditores em cada divisão:

$$\hat{y}^{RF}(x) = \frac{1}{B}\sum_{b=1}^{B} h_b(x)$$

**XGBoost:** modelo aditivo de *M* árvores, com a função objetivo regularizada:

$$\hat{y}^{(m)} = \hat{y}^{(m-1)} + \eta\, f_m(x), \qquad \mathcal{L} = \sum_i \left(y_i - \hat{y}_i\right)^2 + \sum_{m} \left(\gamma T_m + \tfrac{1}{2}\lambda \lVert w_m \rVert^2\right)$$

em que $\eta$ = taxa de aprendizado, $T_m$ = número de folhas e $w_m$ = pesos das folhas da árvore *m*.

**LightGBM:** mesma estrutura aditiva com perda quadrática (*objective = regression*), crescimento *leaf-wise* e divisões por histograma.

## A7. Otimização de hiperparâmetros

Optuna com TPE (semente 42), 20 tentativas por modelo e rodada; objetivo:

$$\min_{\theta}\ RMSE_{val}(\theta) = \sqrt{\frac{1}{n_{val}}\sum_{i \in val}\left(y_i - \hat{y}_i(\theta)\right)^2}$$

Depois da busca, o modelo é reestimado com todo o treino e o melhor $\theta$.

| Modelo | Espaço de busca |
|---|---|
| XGBoost | n_estimators 50–400; learning_rate 0,01–0,2 (log); max_depth 2–8; subsample 0,6–1,0; colsample_bytree 0,6–1,0; min_child_weight 1–20; reg_lambda 0,001–10 (log) |
| LightGBM | n_estimators 50–400; learning_rate 0,01–0,2 (log); max_depth 2–8; num_leaves 4–64; subsample 0,6–1,0; colsample_bytree 0,6–1,0; min_child_samples 5–60; reg_lambda 0,001–10 (log) |
| Random Forest | n_estimators 100–400; max_depth 3–16; min_samples_leaf 1–30; max_features 0,3–1,0 |

Os hiperparâmetros escolhidos em cada rodada estão em `resultados_v10/tabelas/hiperparametros.json`. Nas comparações de grupos e na variável da v9, usaram-se valores fixos (XGB/LGBM: 200 árvores, taxa 0,05, profundidade 3; RF: 300 árvores, profundidade 8, mínimo de 10 por folha).

## A8. Métricas de avaliação

Para cada rodada *k*, com $n_k$ observações de teste:

$$MAE_k = \frac{1}{n_k}\sum_{i=1}^{n_k}\left|y_i - \hat{y}_i\right| \qquad RMSE_k = \sqrt{\frac{1}{n_k}\sum_{i=1}^{n_k}\left(y_i - \hat{y}_i\right)^2}$$

$$R^2_{oos,k} = 1 - \frac{\sum_i \left(y_i - \hat{y}_i\right)^2}{\sum_i \left(y_i - \bar{y}^{\,treino}_k\right)^2}$$

$$Skill^{MAE}_k = 1 - \frac{MAE_k^{modelo}}{MAE_k^{Naïve}} \qquad Skill^{MSE}_k = 1 - \frac{MSE_k^{modelo}}{MSE_k^{Naïve}}$$

**Agregação:** média e desvio-padrão entre as 9 rodadas ($\overline{MAE} = \frac{1}{9}\sum_k MAE_k$) e métricas *pooled* sobre todas as previsões empilhadas.
**Propriedade usada na discussão:** $\arg\min_c E|y-c| = \text{mediana}(y)$ e $\arg\min_c E(y-c)^2 = E(y)$.

## A9. Testes de diferença de perdas

Para o modelo *m* e a referência *r* (Naïve ou OLS), com perda $L(e) = |e|$ ou $L(e) = e^2$:

$$d_{i,t} = L\left(y_{i,t+1} - \hat{y}^{m}_{i,t+1}\right) - L\left(y_{i,t+1} - \hat{y}^{r}_{i,t+1}\right)$$

$$d_{i,t} = \mu + u_{i,t}, \qquad H_0: \mu = 0$$

$\mu$ estimado por OLS sobre as previsões empilhadas, com erros-padrão **clusterizados por empresa**; $\mu < 0$ indica modelo melhor que a referência (lógica de Diebold & Mariano, 1995).
**Critério das hipóteses:** H1 suportada se XGBoost e LightGBM têm $\mu < 0$ significativo contra o OLS e o Naïve nas duas perdas; parcialmente suportada se isso ocorre em apenas uma das perdas.

## A10. OLS em painel

Amostra completa, variáveis winsorizadas a 1%/99%, efeitos fixos de setor ($\alpha_s$) e de ano ($\tau_t$), erros-padrão clusterizados por empresa:

**(1) Persistência e reversão à média:**

$$y_{i,t+1} = \beta_1 ROA_{i,t} + \beta_2 Prej_{i,t} + \beta_3 \left(ROA \times Prej\right)_{i,t} + \beta_4 \Delta LL/AT_{i,t} + \beta_5 Tam_{i,t} + \beta_6 Endiv_{i,t} + \alpha_s + \tau_t + \varepsilon_{i,t+1}$$

**(2) Caixa × *accruals* (Sloan, 1996):**

$$y_{i,t+1} = \beta_1 FCO/AT_{i,t} + \beta_2 Accruals/AT_{i,t} + \beta_3 Prej_{i,t} + \beta_4 \Delta LL/AT_{i,t} + \beta_5 Tam_{i,t} + \beta_6 Endiv_{i,t} + \alpha_s + \tau_t + \varepsilon_{i,t+1}$$

**Predições teóricas:** reversão à média → $\beta_{ROA} < 0$ e $\beta_{\Delta LL/AT} < 0$ para as variações; menor persistência dos *accruals* → $\beta_{Accruals} < \beta_{FCO}$ na variação do lucro e $\beta_{FCO} > \beta_{Accruals}$ no FCL futuro.

## A11. SHAP

Decomposição aditiva de cada previsão (Lundberg & Lee, 2017):

$$\hat{f}(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)$$

$$\phi_j(x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\left[f_{S \cup \{j\}}(x) - f_S(x)\right]$$

calculado com o TreeExplainer sobre o teste de cada rodada (modelo de *boosting* com menor MAE pooled).

**Importância global:** $I_j = \frac{1}{N}\sum_{n=1}^{N}\left|\phi_j(x_n)\right|$ (previsões fora da amostra empilhadas).

**Estabilidade:** correlação de Spearman entre os *rankings*, média dos pares de rodadas $(k, l)$:

$$\rho_s = 1 - \frac{6\sum_j d_j^2}{p(p^2-1)}, \qquad \bar{\rho} = \frac{2}{K(K-1)}\sum_{k<l}\rho_s(k,l)$$

## A12. Análise causal exploratória (DoWhy)

**Ajuste *backdoor*:** se $W$ (confundidores em *t* + efeitos fixos de setor e ano) bloqueia todos os caminhos de porta dos fundos entre *T* e *Y*:

$$E\left[Y \mid do(T = t)\right] = \sum_{w} E\left[Y \mid T = t, W = w\right] P(W = w)$$

**Estimação linear:**

$$Y_{i,t+1} = \alpha + \tau\, T_{i,t} + W_{i,t}'\beta + \varepsilon_{i,t+1}, \qquad \widehat{ATE} = \hat{\tau}$$

com tratamentos contínuos padronizados: $T^{*} = (T - \bar{T})/\sigma_T$, de modo que $\tau$ = efeito de +1 desvio-padrão.

| Estimando | Tratamento *T* (*t*) | Resultado *Y* (*t*+1) | Confundidores *W* (*t*) |
|---|---|---|---|
| E1 | Capex/AT | ΔEBITDA/AT | Tamanho, ROA, Caixa/AT, Endividamento, Variação da receita, Giro + EF |
| E2 | Endividamento | ΔLL/AT | Tamanho, ROA, Giro, Caixa/AT, Capex/AT, Prejuízo + EF |
| E3 | GovAlta (NM/N2) | ΔLL/AT | Tamanho, ROA, Endividamento, Prejuízo + EF |

**Refutações (50 simulações cada):**
- Placebo: $T \leftarrow \pi(T)$ (permutação aleatória); esperado $\hat{\tau}_{placebo} \approx 0$.
- Causa comum aleatória: $W \leftarrow W \cup \{U\}$, $U \sim N(0,1)$; esperado $\hat{\tau}$ inalterado.
- Subamostra: reestimação em 80% das observações; esperado $\hat{\tau}$ estável.

---

# PARTE B — RESULTADOS

## B1. Amostra

| Etapa | Obs. empresa-ano | Empresas |
|---|---|---|
| Empresas-ano possíveis 2011–2024 | 8.540 | 610 |
| Com AT e LL em *t* | 6.107 | 587 |
| Excluídas financeiras e fundos | 5.560 | 538 |
| AT ≥ R$ 10 milhões | 5.250 | 518 |
| Com dados de *t*−1 | 5.110 | 513 |
| **Final ΔLL/AT** | **4.953** | **496** |
| **Final ΔEBITDA/AT** | **4.649** | **470** |
| **Final FCL/AT** | **4.737** | **479** |

Empresas sem observação em 2024 (saída/cancelamento): 146 de 513. Previsões fora da amostra (9 rodadas): 3.241 (ΔLL/AT), 3.053 (ΔEBITDA/AT), 3.110 (FCL/AT).

**Diagnóstico da variável da v9 (ΔLL%, n = 4.948):** LL de *t* negativo em 30,5%; troca de sinal entre *t* e *t*+1 em 17,9%; |ΔLL%| > 100% em 33,2%; |LL*t*| < 1% do AT em 11,3%; mínimo −1.110,2; máximo +1.006,7.

## B2. Estatística descritiva

| Variável | n | Média | DP | P1 | Mediana | P99 | Mín. | Máx. |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | 4.953 | 0,0174 | 1,6404 | −0,6040 | 0,0031 | 0,7696 | −78,75 | 54,95 |
| ΔEBITDA/AT | 4.649 | 0,0446 | 1,1210 | −0,4019 | 0,0120 | 0,7020 | −4,51 | 54,43 |
| FCL/AT | 4.737 | 0,0108 | 0,4843 | −0,6310 | 0,0160 | 0,3490 | −4,13 | 30,61 |
| ΔLL% (v9) | 4.948 | −0,0642 | 31,5306 | −24,1713 | 0,0595 | 19,9780 | −1.110,18 | 1.006,70 |

![Distribuição das variáveis dependentes](resultados_v10/figuras/distribuicao_alvos.png)

## B3. Desempenho preditivo (QP1)

Cenário principal (winsorização 1%/99% no treino). Médias das 9 rodadas (dp entre rodadas) e métricas *pooled*.

**ΔLL/AT**

| Modelo | MAE | dp | RMSE | dp | R²oos | Skill MAE | Skill MSE | MAE pool | RMSE pool | R²oos pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0763 | 0,0098 | 0,1685 | 0,0445 | 0,0051 | 0,0% | 0,0% | 0,0763 | 0,1729 | 0,0081 |
| Média histórica | 0,0896 | 0,0160 | 0,2299 | 0,1612 | −0,9160 | −17,5% | −94,1% | 0,0894 | 0,2705 | −1,4295 |
| OLS | 0,0967 | 0,0233 | 0,1714 | 0,0287 | −0,1888 | −27,3% | −19,6% | 0,0961 | 0,1730 | 0,0062 |
| **Random Forest** | **0,0707** | 0,0099 | **0,1449** | 0,0345 | **0,1869** | **7,3%** | **18,2%** | **0,0708** | **0,1485** | **0,2676** |
| XGBoost | 0,0753 | 0,0154 | 0,1705 | 0,0622 | −0,0449 | 2,0% | −5,2% | 0,0752 | 0,1796 | −0,0703 |
| LightGBM | 0,0779 | 0,0134 | 0,1732 | 0,0488 | −0,1850 | −2,0% | −19,4% | 0,0778 | 0,1787 | −0,0602 |

**ΔEBITDA/AT**

| Modelo | MAE | dp | RMSE | dp | R²oos | Skill MAE | Skill MSE | MAE pool | RMSE pool | R²oos pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0655 | 0,0108 | 0,1187 | 0,0247 | −0,0273 | 0,0% | 0,0% | 0,0655 | 0,1204 | −0,0285 |
| Média histórica | 0,0731 | 0,0109 | 0,1358 | 0,0278 | −0,3607 | −12,0% | −32,3% | 0,0731 | 0,1377 | −0,3444 |
| OLS | 0,0700 | 0,0134 | 0,1213 | 0,0373 | −0,0568 | −7,0% | −2,9% | 0,0697 | 0,1252 | −0,1120 |
| **Random Forest** | **0,0601** | 0,0102 | **0,1062** | 0,0243 | **0,1740** | **8,3%** | **19,5%** | **0,0601** | **0,1082** | **0,1688** |
| XGBoost | 0,0622 | 0,0097 | 0,1123 | 0,0217 | 0,0663 | 5,0% | 9,3% | 0,0621 | 0,1136 | 0,0852 |
| LightGBM | 0,0622 | 0,0098 | 0,1182 | 0,0338 | −0,1070 | 4,7% | −7,1% | 0,0621 | 0,1212 | −0,0428 |

**FCL/AT**

| Modelo | MAE | dp | RMSE | dp | R²oos | Skill MAE | Skill MSE | MAE pool | RMSE pool | R²oos pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0801 | 0,0116 | 0,1300 | 0,0198 | −0,2491 | 0,0% | 0,0% | 0,0802 | 0,1313 | −0,1782 |
| Média histórica | 0,0790 | 0,0095 | 0,1186 | 0,0194 | 0,0082 | 0,8% | 14,1% | 0,0792 | 0,1204 | 0,0095 |
| OLS | 0,0722 | 0,0114 | 0,1070 | 0,0191 | 0,1883 | 9,7% | 30,7% | 0,0723 | 0,1087 | 0,1930 |
| **Random Forest** | **0,0681** | 0,0122 | **0,1042** | 0,0193 | **0,2363** | **14,9%** | **33,9%** | **0,0684** | **0,1062** | **0,2302** |
| XGBoost | 0,0695 | 0,0135 | 0,1052 | 0,0200 | 0,2225 | 13,4% | 32,9% | 0,0699 | 0,1073 | 0,2140 |
| LightGBM | 0,0696 | 0,0120 | 0,1057 | 0,0190 | 0,2134 | 13,1% | 32,2% | 0,0699 | 0,1075 | 0,2105 |

![MAE por rodada](resultados_v10/figuras/mae_por_rodada.png)

![Ganho sobre o Naïve](resultados_v10/figuras/skill_vs_naive.png)

## B4. Testes de diferença de perdas

$\hat{\mu}$ (p-valor), EP clusterizados por empresa. Negativo = modelo melhor que a referência.

| Alvo | Modelo | vs. Naïve, absoluta | vs. Naïve, quadrática | vs. OLS, absoluta | vs. OLS, quadrática |
|---|---|---|---|---|---|
| ΔLL/AT | Média histórica | +0,0132 (<0,001) | +0,0433 (0,241) | −0,0067 (0,131) | +0,0433 (0,295) |
| | OLS | +0,0199 (<0,001) | +0,0001 (0,990) | – | – |
| | Random Forest | −0,0055 (<0,001) | −0,0078 (0,022) | −0,0254 (<0,001) | −0,0079 (<0,001) |
| | XGBoost | −0,0011 (0,478) | +0,0024 (0,534) | −0,0210 (<0,001) | +0,0023 (0,737) |
| | LightGBM | +0,0016 (0,271) | +0,0021 (0,574) | −0,0183 (<0,001) | +0,0020 (0,767) |
| ΔEBITDA/AT | Média histórica | +0,0076 (<0,001) | +0,0045 (0,015) | +0,0034 (0,094) | +0,0033 (0,244) |
| | OLS | +0,0042 (0,001) | +0,0012 (0,467) | – | – |
| | Random Forest | −0,0054 (<0,001) | −0,0028 (0,001) | −0,0096 (<0,001) | −0,0040 (0,036) |
| | XGBoost | −0,0034 (<0,001) | −0,0016 (0,007) | −0,0076 (<0,001) | −0,0028 (0,140) |
| | LightGBM | −0,0034 (0,004) | +0,0002 (0,922) | −0,0076 (<0,001) | −0,0010 (0,724) |
| FCL/AT | Média histórica | −0,0010 (0,635) | −0,0028 (0,026) | +0,0069 (<0,001) | +0,0027 (0,001) |
| | OLS | −0,0079 (<0,001) | −0,0054 (<0,001) | – | – |
| | Random Forest | −0,0118 (<0,001) | −0,0060 (<0,001) | −0,0039 (<0,001) | −0,0005 (0,006) |
| | XGBoost | −0,0103 (<0,001) | −0,0057 (<0,001) | −0,0024 (0,001) | −0,0003 (0,183) |
| | LightGBM | −0,0104 (<0,001) | −0,0057 (<0,001) | −0,0024 (0,002) | −0,0003 (0,267) |

## B5. Condições de fronteira

MAE fora da amostra.

| Alvo | Condição | n | Naïve | Média hist. | OLS | RF | XGB | LGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Pré-COVID (2017–2019) | 1.041 | 0,0756 | 0,0978 | 0,1224 | 0,0703 | 0,0782 | 0,0837 |
| | COVID (2020–2021) | 742 | 0,0866 | 0,0932 | 0,0925 | 0,0819 | 0,0868 | 0,0873 |
| | Pós-COVID (2022–2025) | 1.458 | 0,0714 | 0,0815 | 0,0792 | 0,0654 | 0,0671 | 0,0688 |
| | Lucro em *t* | 2.289 | 0,0509 | 0,0586 | 0,0749 | 0,0502 | 0,0537 | 0,0545 |
| | Prejuízo em *t* | 952 | 0,1373 | 0,1636 | 0,1472 | 0,1201 | 0,1268 | 0,1339 |
| | NM/N2 | 1.724 | 0,0614 | 0,0755 | 0,0820 | 0,0577 | 0,0606 | 0,0622 |
| | N1/Tradicional/Outros | 1.517 | 0,0931 | 0,1052 | 0,1122 | 0,0856 | 0,0917 | 0,0956 |
| ΔEBITDA/AT | Pré-COVID | 963 | 0,0647 | 0,0742 | 0,0794 | 0,0604 | 0,0636 | 0,0662 |
| | COVID | 687 | 0,0804 | 0,0859 | 0,0826 | 0,0735 | 0,0751 | 0,0734 |
| | Pós-COVID | 1.403 | 0,0588 | 0,0661 | 0,0567 | 0,0534 | 0,0547 | 0,0537 |
| | Lucro em *t* | 2.173 | 0,0532 | 0,0586 | 0,0589 | 0,0504 | 0,0510 | 0,0510 |
| | Prejuízo em *t* | 880 | 0,0960 | 0,1088 | 0,0963 | 0,0840 | 0,0894 | 0,0896 |
| | NM/N2 | 1.679 | 0,0620 | 0,0673 | 0,0669 | 0,0566 | 0,0575 | 0,0572 |
| | N1/Tradicional/Outros | 1.374 | 0,0698 | 0,0801 | 0,0731 | 0,0644 | 0,0677 | 0,0681 |
| FCL/AT | Pré-COVID | 987 | 0,0784 | 0,0724 | 0,0705 | 0,0615 | 0,0622 | 0,0637 |
| | COVID | 714 | 0,0895 | 0,0904 | 0,0852 | 0,0836 | 0,0847 | 0,0842 |
| | Pós-COVID | 1.409 | 0,0768 | 0,0783 | 0,0670 | 0,0656 | 0,0677 | 0,0670 |
| | Lucro em *t* | 2.200 | 0,0771 | 0,0764 | 0,0704 | 0,0676 | 0,0688 | 0,0679 |
| | Prejuízo em *t* | 910 | 0,0879 | 0,0861 | 0,0768 | 0,0706 | 0,0724 | 0,0745 |
| | NM/N2 | 1.690 | 0,0784 | 0,0812 | 0,0710 | 0,0677 | 0,0691 | 0,0694 |
| | N1/Tradicional/Outros | 1.420 | 0,0824 | 0,0769 | 0,0739 | 0,0693 | 0,0708 | 0,0704 |

**Redução do MAE do RF sobre o Naïve:** ΔLL/AT: lucro 1,4%, prejuízo 12,5%; ΔEBITDA/AT: lucro 5,3%, prejuízo 12,5%; ΔLL/AT por segmento: NM/N2 6,0%, demais 8,1%. Resultados por setor em `resultados_v10/RESULTADOS_V10.md`.

## B6. Sensibilidade a valores extremos

MAE das previsões empilhadas, com os mesmos hiperparâmetros.

| Alvo | Cenário | n | Naïve | Média hist. | OLS | RF | XGB | LGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Sem tratamento | 3.241 | **0,1471** | 0,1688 | 0,2142 | 0,1695 | 0,1868 | 0,1970 |
| | Winsorização 1/99 | 3.241 | 0,0763 | 0,0894 | 0,0961 | **0,0708** | 0,0752 | 0,0778 |
| | 5/95 + IQR (v9) | 2.734 | 0,0322 | 0,0351 | 0,0319 | **0,0315** | 0,0318 | 0,0318 |
| ΔEBITDA/AT | Sem tratamento | 3.053 | **0,1151** | 0,1311 | 0,1762 | 0,1223 | 0,1251 | 0,1284 |
| | Winsorização 1/99 | 3.053 | 0,0655 | 0,0731 | 0,0697 | **0,0601** | 0,0621 | 0,0621 |
| | 5/95 + IQR (v9) | 2.703 | 0,0372 | 0,0384 | 0,0346 | **0,0344** | 0,0345 | 0,0346 |
| FCL/AT | Sem tratamento | 3.110 | 0,1106 | 0,1062 | 0,1049 | **0,0953** | 0,0997 | 0,0995 |
| | Winsorização 1/99 | 3.110 | 0,0802 | 0,0792 | 0,0723 | **0,0684** | 0,0699 | 0,0699 |
| | 5/95 + IQR (v9) | 2.961 | 0,0598 | 0,0561 | 0,0515 | **0,0498** | 0,0499 | 0,0498 |

R²oos pooled sem tratamento: ΔLL/AT — OLS 0,175, RF −0,029; ΔEBITDA/AT — OLS 0,124, RF −0,038; FCL/AT — RF −0,0004. A exclusão por IQR remove 15,6% (ΔLL/AT), 11,5% (ΔEBITDA/AT) e 4,8% (FCL/AT) das previsões.

## B7. Financeiras × não financeiras

ΔLL/AT, especificação comum (ROA, ROE, ΔLL/AT de *t*, Tamanho, Prejuízo, Caixa/AT), hiperparâmetros fixos, sem *dummies*.

| Grupo | Modelo | n | Empresas | MAE | RMSE | R²oos | Skill MSE |
|---|---|---|---|---|---|---|---|
| Não financeiras | Naïve | 3.241 | 436 | **0,0763** | 0,1729 | 0,0081 | 0,0000 |
| | Média histórica | 3.241 | 436 | 0,0894 | 0,2705 | −1,4295 | −0,9414 |
| | OLS | 3.241 | 436 | 0,0836 | 0,2350 | −0,8337 | −1,1691 |
| | Random Forest | 3.241 | 436 | 0,0787 | 0,2068 | −0,4196 | −0,4493 |
| | XGBoost | 3.241 | 436 | 0,0803 | 0,2055 | −0,4015 | −0,4016 |
| | LightGBM | 3.241 | 436 | 0,0830 | 0,2110 | −0,4776 | −0,6230 |
| Financeiras | Naïve | 308 | 40 | **0,0283** | 0,0794 | −0,0111 | 0,0000 |
| | Média histórica | 308 | 40 | 0,0341 | 0,0916 | −0,3453 | −1,1561 |
| | OLS | 308 | 40 | 0,0342 | 0,0809 | −0,0515 | −0,3321 |
| | Random Forest | 308 | 40 | 0,0288 | 0,0761 | 0,0697 | −0,1434 |
| | XGBoost | 308 | 40 | 0,0317 | 0,0788 | 0,0027 | −0,2154 |
| | LightGBM | 308 | 40 | 0,0326 | 0,0770 | 0,0494 | −1,4379 |

Com 6 preditores, o RF fica 3,1% pior que o Naïve nas não financeiras; com 21 preditores (B3), fica 7,3% melhor.

## B8. Variável dependente da v9 com dados novos

ΔLL%, winsorização 1%/99%, hiperparâmetros fixos.

| Modelo | MAE | RMSE | R²oos | Skill MAE | MAE pool | RMSE pool |
|---|---|---|---|---|---|---|
| **Naïve** | **1,8297** | **4,4633** | **0,0224** | 0,0% | 1,8279 | 4,5305 |
| Média histórica | 2,5339 | 5,1955 | −0,3767 | −39,5% | 2,5300 | 5,2530 |
| OLS | 2,2478 | 4,6565 | −0,0711 | −23,3% | 2,2444 | 4,7166 |
| LightGBM | 2,2667 | 4,8319 | −0,1729 | −24,6% | 2,2615 | 4,8942 |

## B9. OLS em painel

EF de setor e ano; EP clusterizados por empresa. \*\*\* p<0,01; \*\* p<0,05; \* p<0,10.

| Variável (*t*) | ΔLL/AT (1) | ΔLL/AT (2) | ΔEBITDA/AT (1) | ΔEBITDA/AT (2) | FCL/AT (1) | FCL/AT (2) |
|---|---|---|---|---|---|---|
| ROA | −0,4631*** (0,0677) | | −0,2358*** (0,0537) | | 0,4389*** (0,0678) | |
| Prejuízo | −0,0332*** (0,0092) | −0,0151 (0,0115) | −0,0268*** (0,0068) | −0,0240*** (0,0072) | −0,0110 (0,0070) | −0,0139** (0,0063) |
| ROA × Prejuízo | 0,0360 (0,1040) | | −0,1064 (0,0680) | | −0,3569*** (0,0717) | |
| FCO/AT | | −0,2611*** (0,0614) | | −0,2643*** (0,0426) | | 0,4656*** (0,0516) |
| *Accruals*/AT | | −0,3972*** (0,0657) | | −0,3194*** (0,0438) | | 0,0491* (0,0261) |
| ΔLL/AT de *t* | −0,0987*** (0,0302) | −0,1125*** (0,0307) | −0,0057 (0,0288) | −0,0030 (0,0312) | −0,0645*** (0,0199) | −0,0166 (0,0194) |
| Tamanho | 0,0038*** (0,0014) | 0,0033** (0,0014) | 0,0007 (0,0011) | −0,0002 (0,0010) | 0,0061*** (0,0022) | 0,0034* (0,0018) |
| Endividamento | −0,0799*** (0,0293) | −0,0742*** (0,0280) | −0,0285* (0,0153) | −0,0266* (0,0142) | 0,0168 (0,0129) | 0,0092 (0,0098) |
| n | 4.702 | 4.702 | 4.602 | 4.602 | 4.679 | 4.679 |
| R² | 0,237 | 0,212 | 0,165 | 0,152 | 0,111 | 0,164 |

## B10. SHAP (QP2)

Média de |SHAP| nas previsões fora da amostra.

| # | ΔLL/AT (XGBoost) | ΔEBITDA/AT (LightGBM) | FCL/AT (LightGBM) |
|---|---|---|---|
| 1 | ROA 0,0229 | EBITDA/AT 0,0159 | FCL/AT 0,0208 |
| 2 | EBITDA/AT 0,0093 | ΔEBITDA/AT de *t* 0,0051 | Capex/AT 0,0097 |
| 3 | ΔLL/AT de *t* 0,0085 | ROA 0,0036 | EBITDA/AT 0,0084 |
| 4 | Endividamento 0,0076 | Variação da receita 0,0027 | Tamanho 0,0070 |
| 5 | ROE 0,0065 | *Accruals*/AT 0,0026 | ROA 0,0069 |
| 6 | *Accruals*/AT 0,0058 | FCL/AT 0,0019 | Caixa/AT 0,0064 |
| 7 | ΔEBITDA/AT de *t* 0,0051 | Liquidez imediata 0,0019 | Variação da receita 0,0051 |
| 8 | Liquidez imediata 0,0043 | ΔLL/AT de *t* 0,0018 | Giro 0,0041 |
| 9 | Margem líquida 0,0042 | LB/AT 0,0017 | ΔEBITDA/AT de *t* 0,0041 |
| 10 | FCO/AT 0,0038 | FCO/AT 0,0017 | FCO/AT 0,0038 |

**Estabilidade entre rodadas ($\bar{\rho}$):** ΔLL/AT 0,728; ΔEBITDA/AT 0,685; FCL/AT 0,740.

**Spearman entre variáveis dependentes:**

| | ΔLL/AT | ΔEBITDA/AT | FCL/AT |
|---|---|---|---|
| ΔLL/AT | 1,000 | 0,592 | 0,177 |
| ΔEBITDA/AT | 0,592 | 1,000 | 0,496 |
| FCL/AT | 0,177 | 0,496 | 1,000 |

![SHAP ΔLL/AT](resultados_v10/figuras/shap_Y_LL.png)

![SHAP ΔEBITDA/AT](resultados_v10/figuras/shap_Y_EBITDA.png)

![SHAP FCL/AT](resultados_v10/figuras/shap_Y_FCL.png)

## B11. DoWhy (QP3)

| Estimando | n | $\widehat{ATE}$ | IC 95% | Placebo (novo efeito; p) | Causa comum aleatória (novo efeito; p) | Subamostra 80% (novo efeito; p) |
|---|---|---|---|---|---|---|
| E1: Capex/AT (+1 dp) → ΔEBITDA/AT | 4.402 | 0,0056 | [0,0022; 0,0091] | 0,0002; 0,463 | 0,0056; 0,487 | 0,0056; 0,498 |
| E2: Endividamento (+1 dp) → ΔLL/AT | 4.703 | −0,0297 | [−0,0341; −0,0252] | −0,0002; 0,462 | −0,0297; 0,492 | −0,0291; 0,434 |
| E3: NM/N2 → ΔLL/AT | 4.930 | 0,0119 | [0,0031; 0,0208] | −0,0001; 0,495 | 0,0119; 0,449 | 0,0117; 0,463 |

Os três estimandos passam nas refutações (placebo ≈ 0; efeito estável com causa comum aleatória e em subamostras), mas não são tratados como causalmente identificados (confundidores não observados; segmento de listagem atual).

![DAGs](resultados_v10/figuras/dags_dowhy.png)

## B12. Síntese das hipóteses

| Hipótese | vs. Naïve (abs. / quad.) | vs. OLS (abs. / quad.) | Conclusão |
|---|---|---|---|
| **H1a** — ΔLL/AT | XGB: ns / ns · LGBM: ns / ns | XGB: ✓ / ns · LGBM: ✓ / ns | **Não suportada** |
| **H1b** — ΔEBITDA/AT | XGB: ✓ / ✓ · LGBM: ✓ / ns | XGB: ✓ / ns · LGBM: ✓ / ns | **Parcialmente suportada** |
| **H1c** — FCL/AT | XGB: ✓ / ✓ · LGBM: ✓ / ✓ | XGB: ✓ / ns · LGBM: ✓ / ns | **Parcialmente suportada** |
| (RF, não hipotetizado) | ✓ / ✓ nas 3 | ✓ / ✓ nas 3 | Único que supera as duas referências |

✓ = perda significativamente menor (p < 0,05); ns = não significativa.

---

# PARTE C — VERSÃO DE QUALIFICAÇÃO (v9), PARA COMPARAÇÃO

**Variável dependente:** $\Delta LL\%_{i,t+1} = (LL_{i,t+1} - LL_{i,t})/|LL_{i,t}|$.

**12 preditores:** ROA, ROE, LL/LB ($LL/LB$ se $LB > 0$), EBITDA/AT, liquidez imediata, LB/AT, estoques/AT, endividamento ($DTB/AT$), dívida/PL, caixa/AT, $VarLB = (LB_t - LB_{t-1})/|LB_{t-1}|$ e $VarLL_{lag} = (LL_t - LL_{t-1})/|LL_{t-1}|$.

**Tratamento (iteração 5):** winsorização 5%/95% por setor no treino e exclusão por 1,5×IQR → 4.249 → 1.958 observações.

**Testes (iteração 11):** Diebold-Mariano com correção de Harvey, Leybourne e Newbold (1997) e teste-t pareado sobre as 10 rodadas:

$$DM = \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d})}}, \qquad DM_{HLN} = DM\sqrt{\frac{n + 1 - 2h + h(h-1)/n}{n}}$$

**Resultados da v9 (10 rodadas, 2015–2024):**

| Modelo | RMSE (dp) | MAE (dp) | R²oos (dp) |
|---|---|---|---|
| OLS | 24,9264 (24,1187) | 4,2069 (2,4034) | 0,0012 (0,0058) |
| Random Forest | 24,9435 (24,1056) | 4,2261 (2,3940) | −0,0041 (0,0130) |
| XGBoost | 24,9413 (24,1119) | 4,2366 (2,4014) | −0,0035 (0,0137) |
| LightGBM | 24,9320 (24,0977) | 4,2280 (2,3983) | −0,0024 (0,0154) |

XGB × OLS no MAE: p = 0,0062 (a favor do OLS); RMSE equivalente (p > 0,25). DoWhy (N = 1.958): nenhum ATE significativo a 95% (ex.: Caixa/AT +0,7400, IC [−0,2794; 1,7593]; LL/LB −0,2552, IC [−0,5295; 0,0191]). Outliers determinantes: BR Home (2017, y = −471,15) e Lojas Quero-Quero (2024, y = −1.110,18).

**Leitura comparativa:** com a mesma base atualizada, a variável da v9 continua sem previsibilidade (B8); com as variáveis escaladas pelo ativo, o R²oos sobe de 0,001 para até 0,27 (RF, ΔLL/AT, pooled) e o Random Forest passa a superar as referências simples.
