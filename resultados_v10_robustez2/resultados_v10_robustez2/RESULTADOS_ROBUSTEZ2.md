# RESULTADOS_ROBUSTEZ2

Data: 15/12/2026 20:19. Tempo: 4265 s. Hiperparâmetros reaproveitados de `hiperparametros.json` (Optuna não executado). p-valores: teste t sobre as 9 médias anuais da diferença de perdas (8 g.l.). Q1 = regressão na mediana.

**Trava (rodada 2016 de ΔLL/AT):** reproduz exatamente. Diferenças máximas: RandomForest 2.2e-16, XGBoost 4.0e-08, LightGBM 9.7e-17, y 4.4e-16.

**RF com perda absoluta:** incluído (90 s na primeira rodada).

## 1. Variantes (y winsorizado)

| Variante | Alvo | Modelo | MAE | Ganho s/ Naïve (%) | Ganho médio rodadas (%) | p abs vs Naïve | p quad vs Naïve | p abs vs Q1 | p abs vs V0 | p quad vs V0 |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 | ΔLL/AT | OLS | 0.0961 | -26.1 | -27.3 | 0.023 | 0.992 | 0.024 | – | – |
| V0 | ΔLL/AT | RandomForest | 0.0708 | 7.2 | 7.3 | 0.008 | 0.090 | 0.110 | – | – |
| V0 | ΔLL/AT | XGBoost | 0.0752 | 1.4 | 2.0 | 0.686 | 0.585 | 0.806 | – | – |
| V0 | ΔLL/AT | LightGBM | 0.0778 | -2.0 | -2.0 | 0.527 | 0.697 | 0.339 | – | – |
| V1 | ΔLL/AT | RandomForest | 0.0689 | 9.7 | 9.7 | 0.006 | 0.141 | 0.031 | 0.024 | 0.507 |
| V1 | ΔLL/AT | XGBoost | 0.0710 | 6.9 | 6.7 | 0.012 | 0.284 | 0.133 | 0.200 | 0.313 |
| V1 | ΔLL/AT | LightGBM | 0.0706 | 7.4 | 7.4 | 0.003 | 0.198 | 0.195 | 0.007 | 0.262 |
| V3 | ΔLL/AT | OLS | 0.0959 | -25.7 | -26.9 | 0.024 | 0.996 | 0.025 | 0.170 | 0.767 |
| V3 | ΔLL/AT | RandomForest | 0.0706 | 7.4 | 7.4 | 0.008 | 0.091 | 0.103 | 0.364 | 0.797 |
| V3 | ΔLL/AT | XGBoost | 0.0761 | 0.2 | 0.8 | 0.968 | 0.482 | 0.643 | 0.162 | 0.350 |
| V3 | ΔLL/AT | LightGBM | 0.0773 | -1.4 | -1.3 | 0.636 | 0.763 | 0.389 | 0.081 | 0.084 |
| V4 | ΔLL/AT | OLS | 0.0968 | -27.0 | -28.2 | 0.022 | 0.977 | 0.023 | 0.049 | 0.427 |
| V4 | ΔLL/AT | RandomForest | 0.0708 | 7.1 | 7.2 | 0.010 | 0.099 | 0.129 | 0.594 | 0.242 |
| V4 | ΔLL/AT | XGBoost | 0.0753 | 1.2 | 1.8 | 0.738 | 0.704 | 0.788 | 0.777 | 0.383 |
| V4 | ΔLL/AT | LightGBM | 0.0772 | -1.2 | -1.1 | 0.687 | 0.782 | 0.416 | 0.064 | 0.060 |
| V5 | ΔLL/AT | OLS | 0.0961 | -26.1 | -27.3 | 0.023 | 0.992 | 0.024 | – | – |
| V5 | ΔLL/AT | RandomForest | 0.0712 | 6.6 | 6.7 | 0.012 | 0.124 | 0.161 | 0.004 | 0.053 |
| V5 | ΔLL/AT | XGBoost | 0.0765 | -0.4 | 0.1 | 0.875 | 0.433 | 0.572 | 0.024 | 0.097 |
| V5 | ΔLL/AT | LightGBM | 0.0780 | -2.2 | -2.2 | 0.496 | 0.780 | 0.316 | 0.689 | 0.298 |
| V0 | ΔEBITDA/AT | OLS | 0.0697 | -6.3 | -6.9 | 0.160 | 0.473 | 0.014 | – | – |
| V0 | ΔEBITDA/AT | RandomForest | 0.0601 | 8.3 | 8.3 | 0.000 | 0.004 | 0.125 | – | – |
| V0 | ΔEBITDA/AT | XGBoost | 0.0621 | 5.2 | 5.0 | 0.013 | 0.093 | 0.270 | – | – |
| V0 | ΔEBITDA/AT | LightGBM | 0.0621 | 5.2 | 4.7 | 0.114 | 0.902 | 0.485 | – | – |
| V1 | ΔEBITDA/AT | RandomForest | 0.0595 | 9.2 | 9.3 | 0.000 | 0.012 | 0.004 | 0.210 | 0.336 |
| V1 | ΔEBITDA/AT | XGBoost | 0.0598 | 8.7 | 8.9 | 0.001 | 0.007 | 0.096 | 0.153 | 0.276 |
| V1 | ΔEBITDA/AT | LightGBM | 0.0599 | 8.6 | 8.8 | 0.001 | 0.005 | 0.143 | 0.331 | 0.385 |
| V3 | ΔEBITDA/AT | OLS | 0.0695 | -6.1 | -6.7 | 0.166 | 0.471 | 0.014 | 0.288 | 0.912 |
| V3 | ΔEBITDA/AT | RandomForest | 0.0602 | 8.2 | 8.2 | 0.001 | 0.005 | 0.205 | 0.772 | 0.535 |
| V3 | ΔEBITDA/AT | XGBoost | 0.0620 | 5.3 | 5.0 | 0.017 | 0.431 | 0.312 | 0.661 | 0.383 |
| V3 | ΔEBITDA/AT | LightGBM | 0.0620 | 5.3 | 4.8 | 0.102 | 0.979 | 0.489 | 0.713 | 0.386 |
| V4 | ΔEBITDA/AT | OLS | 0.0696 | -6.2 | -6.8 | 0.155 | 0.473 | 0.013 | 0.439 | 0.898 |
| V4 | ΔEBITDA/AT | RandomForest | 0.0602 | 8.1 | 8.2 | 0.000 | 0.004 | 0.146 | 0.400 | 0.534 |
| V4 | ΔEBITDA/AT | XGBoost | 0.0623 | 4.9 | 4.5 | 0.044 | 0.657 | 0.291 | 0.452 | 0.328 |
| V4 | ΔEBITDA/AT | LightGBM | 0.0622 | 5.1 | 4.6 | 0.121 | 0.952 | 0.450 | 0.506 | 0.537 |
| V5 | ΔEBITDA/AT | OLS | 0.0697 | -6.4 | -7.0 | 0.154 | 0.468 | 0.013 | 0.123 | 0.143 |
| V5 | ΔEBITDA/AT | RandomForest | 0.0603 | 8.0 | 8.0 | 0.000 | 0.004 | 0.234 | 0.118 | 0.551 |
| V5 | ΔEBITDA/AT | XGBoost | 0.0621 | 5.2 | 5.0 | 0.018 | 0.608 | 0.306 | 0.982 | 0.334 |
| V5 | ΔEBITDA/AT | LightGBM | 0.0619 | 5.5 | 5.1 | 0.077 | 0.996 | 0.516 | 0.357 | 0.332 |
| V0 | FCL/AT | OLS | 0.0723 | 9.9 | 9.7 | 0.001 | 0.003 | 0.013 | – | – |
| V0 | FCL/AT | RandomForest | 0.0684 | 14.7 | 14.9 | 0.000 | 0.003 | 0.885 | – | – |
| V0 | FCL/AT | XGBoost | 0.0699 | 12.9 | 13.4 | 0.001 | 0.004 | 0.396 | – | – |
| V0 | FCL/AT | LightGBM | 0.0699 | 12.9 | 13.1 | 0.001 | 0.004 | 0.274 | – | – |
| V1 | FCL/AT | RandomForest | 0.0668 | 16.7 | 17.0 | 0.000 | 0.003 | 0.041 | 0.007 | 0.401 |
| V1 | FCL/AT | XGBoost | 0.0670 | 16.5 | 16.6 | 0.000 | 0.004 | 0.038 | 0.035 | 0.827 |
| V1 | FCL/AT | LightGBM | 0.0670 | 16.5 | 16.7 | 0.000 | 0.005 | 0.027 | 0.009 | 0.680 |
| V3 | FCL/AT | OLS | 0.0720 | 10.2 | 10.2 | 0.001 | 0.003 | 0.012 | 0.124 | 0.757 |
| V3 | FCL/AT | RandomForest | 0.0684 | 14.7 | 15.0 | 0.000 | 0.003 | 0.854 | 0.327 | 0.241 |
| V3 | FCL/AT | XGBoost | 0.0695 | 13.3 | 13.7 | 0.001 | 0.003 | 0.506 | 0.156 | 0.315 |
| V3 | FCL/AT | LightGBM | 0.0699 | 12.9 | 13.2 | 0.001 | 0.004 | 0.318 | 0.979 | 0.918 |
| V4 | FCL/AT | OLS | 0.0723 | 9.8 | 9.7 | 0.001 | 0.003 | 0.012 | 0.234 | 0.893 |
| V4 | FCL/AT | RandomForest | 0.0684 | 14.7 | 15.0 | 0.000 | 0.003 | 0.840 | 0.345 | 0.251 |
| V4 | FCL/AT | XGBoost | 0.0695 | 13.4 | 13.8 | 0.001 | 0.003 | 0.490 | 0.218 | 0.476 |
| V4 | FCL/AT | LightGBM | 0.0696 | 13.2 | 13.4 | 0.001 | 0.004 | 0.364 | 0.008 | 0.236 |
| V5 | FCL/AT | OLS | 0.0723 | 9.9 | 9.7 | 0.001 | 0.003 | 0.013 | – | – |
| V5 | FCL/AT | RandomForest | 0.0683 | 14.8 | 15.0 | 0.000 | 0.003 | 0.809 | 0.169 | 0.363 |
| V5 | FCL/AT | XGBoost | 0.0699 | 12.9 | 13.3 | 0.001 | 0.004 | 0.357 | 0.800 | 0.763 |
| V5 | FCL/AT | LightGBM | 0.0699 | 12.9 | 13.2 | 0.001 | 0.004 | 0.330 | 0.924 | 0.075 |

## 2. V0 e V1 contra o y bruto

| Variante | Alvo | Modelo | MAE | Ganho s/ Naïve (%) | p abs vs Naïve | p abs vs Q1 | p abs vs V0 |
|---|---|---|---|---|---|---|---|
| V0 | ΔLL/AT | OLS | 0.1656 | -12.6 | 0.018 | 0.025 | – |
| V0 | ΔLL/AT | RandomForest | 0.1416 | 3.8 | 0.009 | 0.460 | – |
| V0 | ΔLL/AT | XGBoost | 0.1451 | 1.3 | 0.358 | 0.608 | – |
| V0 | ΔLL/AT | LightGBM | 0.1476 | -0.4 | 0.800 | 0.290 | – |
| V1 | ΔLL/AT | RandomForest | 0.1397 | 5.0 | 0.006 | 0.165 | 0.024 |
| V1 | ΔLL/AT | XGBoost | 0.1418 | 3.6 | 0.012 | 0.634 | 0.225 |
| V1 | ΔLL/AT | LightGBM | 0.1412 | 4.0 | 0.003 | 0.480 | 0.007 |
| V0 | ΔEBITDA/AT | OLS | 0.1168 | -1.4 | 0.541 | 0.014 | – |
| V0 | ΔEBITDA/AT | RandomForest | 0.1097 | 4.7 | 0.000 | 0.711 | – |
| V0 | ΔEBITDA/AT | XGBoost | 0.1113 | 3.4 | 0.004 | 0.196 | – |
| V0 | ΔEBITDA/AT | LightGBM | 0.1106 | 4.0 | 0.004 | 0.430 | – |
| V1 | ΔEBITDA/AT | RandomForest | 0.1088 | 5.5 | 0.000 | 0.769 | 0.214 |
| V1 | ΔEBITDA/AT | XGBoost | 0.1094 | 5.0 | 0.001 | 0.918 | 0.159 |
| V1 | ΔEBITDA/AT | LightGBM | 0.1095 | 4.9 | 0.001 | 0.847 | 0.367 |
| V0 | FCL/AT | OLS | 0.0928 | 6.1 | 0.009 | 0.013 | – |
| V0 | FCL/AT | RandomForest | 0.0889 | 10.0 | 0.002 | 0.850 | – |
| V0 | FCL/AT | XGBoost | 0.0902 | 8.7 | 0.004 | 0.424 | – |
| V0 | FCL/AT | LightGBM | 0.0903 | 8.6 | 0.004 | 0.287 | – |
| V1 | FCL/AT | RandomForest | 0.0872 | 11.7 | 0.001 | 0.038 | 0.007 |
| V1 | FCL/AT | XGBoost | 0.0874 | 11.5 | 0.001 | 0.038 | 0.030 |
| V1 | FCL/AT | LightGBM | 0.0874 | 11.5 | 0.001 | 0.027 | 0.009 |

## 3. SHAP do Random Forest (10 primeiras variáveis)

- **V0 ΔLL/AT** (estabilidade entre rodadas, Spearman médio 0.83): ROA 0.0136; EBITDA_AT 0.0098; dLL_AT 0.0053; Accruals_AT 0.0043; EndivTotal 0.0041; dEBITDA_AT 0.0022; LiqImediata 0.0019; FCL_AT 0.0015; ROE 0.0014; MargemLiq 0.0014
- **V5 ΔLL/AT** (estabilidade entre rodadas, Spearman médio 0.82): ROA 0.0153; EBITDA_AT 0.0109; dLL_AT 0.0059; EndivTotal 0.0043; dEBITDA_AT 0.0024; LiqImediata 0.0019; ROE 0.0019; FCL_AT 0.0018; CFO_AT 0.0017; MargemLiq 0.0017
- **V0 ΔEBITDA/AT** (estabilidade entre rodadas, Spearman médio 0.78): EBITDA_AT 0.0123; ROA 0.0038; dEBITDA_AT 0.0032; Accruals_AT 0.0025; VarRec 0.0018; dLL_AT 0.0018; LiqImediata 0.0013; LB_AT 0.0010; MargemEBITDA 0.0010; FCL_AT 0.0008
- **V5 ΔEBITDA/AT** (estabilidade entre rodadas, Spearman médio 0.72): EBITDA_AT 0.0127; ROA 0.0040; dEBITDA_AT 0.0039; dLL_AT 0.0022; VarRec 0.0018; LiqImediata 0.0013; MargemEBITDA 0.0012; LB_AT 0.0011; EndivTotal 0.0010; CFO_AT 0.0008
- **V0 FCL/AT** (estabilidade entre rodadas, Spearman médio 0.75): FCL_AT 0.0246; EBITDA_AT 0.0059; Capex_AT 0.0056; CFO_AT 0.0052; ROA 0.0050; CaixaAtivo 0.0038; VarRec 0.0033; Tamanho 0.0027; Giro 0.0027; EstoqueAtivo 0.0015
- **V5 FCL/AT** (estabilidade entre rodadas, Spearman médio 0.75): FCL_AT 0.0243; EBITDA_AT 0.0058; Capex_AT 0.0055; CFO_AT 0.0055; ROA 0.0053; CaixaAtivo 0.0038; VarRec 0.0035; Tamanho 0.0028; Giro 0.0026; EstoqueAtivo 0.0015

## 4. Painel: CFO/AT = Accruals/AT (especificação 2) e perda de observações

| Alvo | n_painel | n_amostra_final | coef_CFO | coef_Accruals | dif | p_igualdade | confere_com_ols_painel |
|---|---|---|---|---|---|---|---|
| ΔLL/AT | 4702 | 4953 | -0.2611 | -0.3972 | 0.1361 | 0.0025 | 0.0000 |
| ΔEBITDA/AT | 4602 | 4649 | -0.2643 | -0.3194 | 0.0551 | 0.1089 | 0.0000 |
| FCL/AT | 4679 | 4737 | 0.4656 | 0.0491 | 0.4165 | 0.0000 | 0.0000 |

| Variavel | FCL/AT | ΔEBITDA/AT | ΔLL/AT |
|---|---|---|---|
| Accruals_AT | 56 | 46 | 249 |
| CFO_AT | 56 | 46 | 249 |
| EndivTotal | 7 | 4 | 23 |
| Prejuizo | 0 | 0 | 0 |
| ROA | 0 | 0 | 0 |
| Tamanho | 0 | 0 | 0 |
| dLL_AT | 1 | 1 | 1 |

## 5. Tabela 10: n por cenário

| Alvo | Cenario | n |
|---|---|---|
| FCL/AT | sem_tratamento | 3110 |
| FCL/AT | winsor_1_99 | 3110 |
| FCL/AT | winsor_5_95_iqr | 2961 |
| ΔEBITDA/AT | sem_tratamento | 3053 |
| ΔEBITDA/AT | winsor_1_99 | 3053 |
| ΔEBITDA/AT | winsor_5_95_iqr | 2703 |
| ΔLL/AT | sem_tratamento | 3241 |
| ΔLL/AT | winsor_1_99 | 3241 |
| ΔLL/AT | winsor_5_95_iqr | 2734 |

## 6. PL ≤ 0

| Alvo | amostra_n | PL_menor_igual_0 | pct | previsoes_PL_menor_igual_0 | pct_previsoes |
|---|---|---|---|---|---|
| ΔLL/AT | 4953 | 559 | 11.2861 | 404 | 12.4653 |
| ΔEBITDA/AT | 4649 | 459 | 9.8731 | 344 | 11.2676 |
| FCL/AT | 4737 | 505 | 10.6608 | 368 | 11.8328 |

## 7. Coeficientes e erros-padrão do painel (de ols_painel.csv)

| Alvo | Especificacao | Variavel | Coef | EP | p_valor | n | R2 |
|---|---|---|---|---|---|---|---|
| ΔLL/AT | (1) Persistência | ROA | -0.4631 | 0.0677 | 0.0000 | 4702 | 0.2368 |
| ΔLL/AT | (1) Persistência | Prejuizo | -0.0332 | 0.0092 | 0.0003 | 4702 | 0.2368 |
| ΔLL/AT | (1) Persistência | ROA:Prejuizo | 0.0360 | 0.1040 | 0.7290 | 4702 | 0.2368 |
| ΔLL/AT | (1) Persistência | dLL_AT | -0.0987 | 0.0302 | 0.0011 | 4702 | 0.2368 |
| ΔLL/AT | (1) Persistência | Tamanho | 0.0038 | 0.0014 | 0.0070 | 4702 | 0.2368 |
| ΔLL/AT | (1) Persistência | EndivTotal | -0.0799 | 0.0293 | 0.0064 | 4702 | 0.2368 |
| ΔLL/AT | (2) Caixa × accruals | CFO_AT | -0.2611 | 0.0614 | 0.0000 | 4702 | 0.2124 |
| ΔLL/AT | (2) Caixa × accruals | Accruals_AT | -0.3972 | 0.0657 | 0.0000 | 4702 | 0.2124 |
| ΔLL/AT | (2) Caixa × accruals | Prejuizo | -0.0151 | 0.0115 | 0.1893 | 4702 | 0.2124 |
| ΔLL/AT | (2) Caixa × accruals | dLL_AT | -0.1125 | 0.0307 | 0.0002 | 4702 | 0.2124 |
| ΔLL/AT | (2) Caixa × accruals | Tamanho | 0.0033 | 0.0014 | 0.0165 | 4702 | 0.2124 |
| ΔLL/AT | (2) Caixa × accruals | EndivTotal | -0.0742 | 0.0280 | 0.0080 | 4702 | 0.2124 |
| ΔEBITDA/AT | (1) Persistência | ROA | -0.2358 | 0.0537 | 0.0000 | 4602 | 0.1648 |
| ΔEBITDA/AT | (1) Persistência | Prejuizo | -0.0268 | 0.0068 | 0.0001 | 4602 | 0.1648 |
| ΔEBITDA/AT | (1) Persistência | ROA:Prejuizo | -0.1064 | 0.0680 | 0.1177 | 4602 | 0.1648 |
| ΔEBITDA/AT | (1) Persistência | dLL_AT | -0.0057 | 0.0288 | 0.8429 | 4602 | 0.1648 |
| ΔEBITDA/AT | (1) Persistência | Tamanho | 0.0007 | 0.0011 | 0.5355 | 4602 | 0.1648 |
| ΔEBITDA/AT | (1) Persistência | EndivTotal | -0.0285 | 0.0153 | 0.0627 | 4602 | 0.1648 |
| ΔEBITDA/AT | (2) Caixa × accruals | CFO_AT | -0.2643 | 0.0426 | 0.0000 | 4602 | 0.1523 |
| ΔEBITDA/AT | (2) Caixa × accruals | Accruals_AT | -0.3194 | 0.0438 | 0.0000 | 4602 | 0.1523 |
| ΔEBITDA/AT | (2) Caixa × accruals | Prejuizo | -0.0240 | 0.0072 | 0.0009 | 4602 | 0.1523 |
| ΔEBITDA/AT | (2) Caixa × accruals | dLL_AT | -0.0030 | 0.0312 | 0.9242 | 4602 | 0.1523 |
| ΔEBITDA/AT | (2) Caixa × accruals | Tamanho | -0.0002 | 0.0010 | 0.8068 | 4602 | 0.1523 |
| ΔEBITDA/AT | (2) Caixa × accruals | EndivTotal | -0.0266 | 0.0142 | 0.0608 | 4602 | 0.1523 |
| FCL/AT | (1) Persistência | ROA | 0.4389 | 0.0678 | 0.0000 | 4679 | 0.1115 |
| FCL/AT | (1) Persistência | Prejuizo | -0.0110 | 0.0070 | 0.1163 | 4679 | 0.1115 |
| FCL/AT | (1) Persistência | ROA:Prejuizo | -0.3569 | 0.0717 | 0.0000 | 4679 | 0.1115 |
| FCL/AT | (1) Persistência | dLL_AT | -0.0645 | 0.0199 | 0.0012 | 4679 | 0.1115 |
| FCL/AT | (1) Persistência | Tamanho | 0.0061 | 0.0022 | 0.0052 | 4679 | 0.1115 |
| FCL/AT | (1) Persistência | EndivTotal | 0.0168 | 0.0129 | 0.1931 | 4679 | 0.1115 |
| FCL/AT | (2) Caixa × accruals | CFO_AT | 0.4656 | 0.0516 | 0.0000 | 4679 | 0.1642 |
| FCL/AT | (2) Caixa × accruals | Accruals_AT | 0.0491 | 0.0261 | 0.0598 | 4679 | 0.1642 |
| FCL/AT | (2) Caixa × accruals | Prejuizo | -0.0139 | 0.0063 | 0.0265 | 4679 | 0.1642 |
| FCL/AT | (2) Caixa × accruals | dLL_AT | -0.0166 | 0.0194 | 0.3918 | 4679 | 0.1642 |
| FCL/AT | (2) Caixa × accruals | Tamanho | 0.0034 | 0.0018 | 0.0601 | 4679 | 0.1642 |
| FCL/AT | (2) Caixa × accruals | EndivTotal | 0.0092 | 0.0098 | 0.3476 | 4679 | 0.1642 |
