# Benchmarks adicionais da v10 — reversão à média, lineares regularizados e mediana

Data: 08/11/2026 15:14. Mesmos dados, 9 rodadas (teste 2016–2024; previsões 2017–2025) e pré-processamento da v10 (blocos 1–5 do `pipeline_v10.py`, executados sem modificação). RF, XGBoost, LightGBM, OLS, Naïve e média histórica: previsões existentes de `resultados_v10/tabelas/previsoes_<alvo>.csv` (não retreinados).

**Trava 1 (rodadas, chaves firm+Ano e y idênticos às previsões da v10):** APROVADA — ΔLL/AT: 3241 previsões, 0 chaves sem par, dif. máx. de y 4.4e-16; ΔEBITDA/AT: 3053 previsões, 0 chaves sem par, dif. máx. de y 1.0e-16; FCL/AT: 3110 previsões, 0 chaves sem par, dif. máx. de y 1.0e-16.

**Modelos novos:** R1 = OLS(constante + nível corrente do alvo: ROA, EBITDA/AT ou FCL/AT); R2 = OLS(constante + nível + variação corrente [ΔLL/AT de t; ΔEBITDA/AT de t; EBITDA/AT para FCL/AT] + prejuízo + nível×prejuízo); L1 Ridge, L2 Lasso, L3 Elastic Net (l1_ratio 0,5) e Q1 regressão na mediana (QuantileRegressor, penalização L1), com os 21 preditores e dummies de setor/segmento, sem VIF; regularização escolhida em grade logarítmica de 20 valores (1e-4 a 1e1) por validação com origem móvel dentro do treino (últimos 3 anos com ≥ 3 anos anteriores; 2 divisões na 1ª rodada), critério MAE. Valores escolhidos em `regularizacao_por_rodada.csv`.

## Desempenho — avaliação contra y winsorizado (v10)

### ΔLL/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0763 | 0,1729 | 0,0% | 0,0763 | 0,0098 | 0,1685 | 0,0051 | 0,0% |
| Média histórica | 0,0894 | 0,2705 | -17,3% | 0,0896 | 0,0160 | 0,2299 | -0,9160 | -17,5% |
| OLS | 0,0961 | 0,1730 | -26,1% | 0,0967 | 0,0233 | 0,1714 | -0,1888 | -27,3% |
| Random Forest | 0,0708 | 0,1485 | 7,2% | 0,0707 | 0,0099 | 0,1449 | 0,1869 | 7,3% |
| XGBoost | 0,0752 | 0,1796 | 1,4% | 0,0753 | 0,0154 | 0,1705 | -0,0449 | 2,0% |
| LightGBM | 0,0778 | 0,1787 | -2,0% | 0,0779 | 0,0134 | 0,1732 | -0,1850 | -2,0% |
| R1 – Reversão (nível) | 0,0927 | 0,2684 | -21,6% | 0,0931 | 0,0219 | 0,2522 | -1,9434 | -22,4% |
| R2 – Reversão com prejuízo | 0,0854 | 0,2253 | -11,9% | 0,0854 | 0,0099 | 0,2159 | -1,0141 | -12,5% |
| L1 – Ridge | 0,0881 | 0,1732 | -15,6% | 0,0883 | 0,0134 | 0,1713 | -0,2076 | -16,8% |
| L2 – Lasso | 0,0820 | 0,1769 | -7,5% | 0,0823 | 0,0177 | 0,1724 | -0,2767 | -8,9% |
| L3 – Elastic Net | 0,0821 | 0,1896 | -7,6% | 0,0824 | 0,0179 | 0,1821 | -0,4863 | -9,0% |
| Q1 – Mediana (L1) | 0,0743 | 0,1732 | 2,6% | 0,0742 | 0,0085 | 0,1697 | -0,1742 | 2,3% |

### ΔEBITDA/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0655 | 0,1204 | 0,0% | 0,0655 | 0,0108 | 0,1187 | -0,0273 | 0,0% |
| Média histórica | 0,0731 | 0,1377 | -11,5% | 0,0731 | 0,0109 | 0,1358 | -0,3607 | -12,0% |
| OLS | 0,0697 | 0,1252 | -6,3% | 0,0700 | 0,0134 | 0,1213 | -0,0568 | -6,9% |
| Random Forest | 0,0601 | 0,1082 | 8,3% | 0,0601 | 0,0102 | 0,1062 | 0,1740 | 8,3% |
| XGBoost | 0,0621 | 0,1136 | 5,2% | 0,0622 | 0,0097 | 0,1123 | 0,0663 | 5,0% |
| LightGBM | 0,0621 | 0,1212 | 5,2% | 0,0622 | 0,0098 | 0,1182 | -0,1070 | 4,7% |
| R1 – Reversão (nível) | 0,0759 | 0,1203 | -15,8% | 0,0763 | 0,0198 | 0,1188 | -0,0982 | -17,1% |
| R2 – Reversão com prejuízo | 0,0692 | 0,1117 | -5,6% | 0,0694 | 0,0130 | 0,1109 | 0,0646 | -6,2% |
| L1 – Ridge | 0,0743 | 0,1337 | -13,4% | 0,0748 | 0,0186 | 0,1295 | -0,2224 | -14,2% |
| L2 – Lasso | 0,0695 | 0,1195 | -6,0% | 0,0699 | 0,0215 | 0,1176 | -0,1144 | -8,5% |
| L3 – Elastic Net | 0,0693 | 0,1191 | -5,8% | 0,0698 | 0,0210 | 0,1172 | -0,1059 | -8,2% |
| Q1 – Mediana (L1) | 0,0609 | 0,1099 | 7,1% | 0,0608 | 0,0106 | 0,1075 | 0,1525 | 7,3% |

### FCL/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0802 | 0,1313 | 0,0% | 0,0801 | 0,0116 | 0,1300 | -0,2491 | 0,0% |
| Média histórica | 0,0792 | 0,1204 | 1,2% | 0,0790 | 0,0095 | 0,1186 | 0,0082 | 0,7% |
| OLS | 0,0723 | 0,1087 | 9,9% | 0,0722 | 0,0114 | 0,1070 | 0,1883 | 9,7% |
| Random Forest | 0,0684 | 0,1062 | 14,7% | 0,0681 | 0,0122 | 0,1042 | 0,2363 | 14,9% |
| XGBoost | 0,0699 | 0,1073 | 12,9% | 0,0695 | 0,0135 | 0,1052 | 0,2225 | 13,4% |
| LightGBM | 0,0699 | 0,1075 | 12,9% | 0,0696 | 0,0120 | 0,1057 | 0,2134 | 13,1% |
| R1 – Reversão (nível) | 0,0735 | 0,1130 | 8,4% | 0,0733 | 0,0123 | 0,1109 | 0,1312 | 8,3% |
| R2 – Reversão com prejuízo | 0,0722 | 0,1107 | 10,0% | 0,0719 | 0,0123 | 0,1085 | 0,1699 | 10,1% |
| L1 – Ridge | 0,0712 | 0,1087 | 11,2% | 0,0711 | 0,0114 | 0,1069 | 0,1883 | 11,2% |
| L2 – Lasso | 0,0703 | 0,1074 | 12,4% | 0,0701 | 0,0114 | 0,1056 | 0,2139 | 12,4% |
| L3 – Elastic Net | 0,0703 | 0,1074 | 12,4% | 0,0700 | 0,0114 | 0,1056 | 0,2136 | 12,5% |
| Q1 – Mediana (L1) | 0,0685 | 0,1067 | 14,6% | 0,0683 | 0,0123 | 0,1046 | 0,2309 | 14,8% |

### Melhor benchmark simples (menor MAE pool entre Naïve, R1, R2, OLS, L1, L2, L3, Q1) — y winsorizado (v10)

| Alvo | Melhor benchmark simples | MAE benchmark | MAE RF | Ganho de MAE do RF sobre o benchmark |
|---|---|---|---|---|
| ΔLL/AT | Q1 – Mediana (L1) | 0,0743 | 0,0708 | 4,7% |
| ΔEBITDA/AT | Q1 – Mediana (L1) | 0,0609 | 0,0601 | 1,2% |
| FCL/AT | Q1 – Mediana (L1) | 0,0685 | 0,0684 | 0,1% |

### Testes contra o melhor benchmark simples — y winsorizado (v10)

Diferença média de perdas por observação (modelo − benchmark; negativo = modelo melhor). p (a): EP clusterizados por empresa; p (d): teste t sobre as 9 médias anuais (8 g.l.).

| Alvo | Benchmark | Modelo | Perda | Dif. média | p (a) empresa | p (d) médias anuais |
|---|---|---|---|---|---|---|
| ΔLL/AT | Q1 – Mediana (L1) | Random Forest | absoluta | -0,00352 | 0,143 | 0,110 |
| ΔLL/AT | Q1 – Mediana (L1) | Random Forest | quadratica | -0,00792 | 0,212 | 0,159 |
| ΔLL/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00089 | 0,724 | 0,806 |
| ΔLL/AT | Q1 – Mediana (L1) | XGBoost | quadratica | +0,00226 | 0,794 | 0,810 |
| ΔLL/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00352 | 0,069 | 0,339 |
| ΔLL/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,00195 | 0,721 | 0,814 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | Random Forest | absoluta | -0,00075 | 0,338 | 0,125 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | Random Forest | quadratica | -0,00037 | 0,494 | 0,272 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00123 | 0,145 | 0,270 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | XGBoost | quadratica | +0,00081 | 0,238 | 0,434 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00123 | 0,308 | 0,485 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,00261 | 0,206 | 0,407 |
| FCL/AT | Q1 – Mediana (L1) | Random Forest | absoluta | -0,00007 | 0,902 | 0,885 |
| FCL/AT | Q1 – Mediana (L1) | Random Forest | quadratica | -0,00012 | 0,456 | 0,709 |
| FCL/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00137 | 0,031 | 0,396 |
| FCL/AT | Q1 – Mediana (L1) | XGBoost | quadratica | +0,00011 | 0,569 | 0,869 |
| FCL/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00135 | 0,057 | 0,274 |
| FCL/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,00016 | 0,435 | 0,744 |

## Desempenho — avaliação contra y bruto

### ΔLL/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,1471 | 1,4537 | 0,0% | 0,1490 | 0,0753 | 1,1052 | 0,0004 | 0,0% |
| Média histórica | 0,1602 | 1,5371 | -9,0% | 0,1624 | 0,0833 | 1,1493 | -0,0234 | -8,9% |
| OLS | 0,1656 | 1,4041 | -12,6% | 0,1679 | 0,0916 | 1,0648 | 0,0940 | -11,8% |
| Random Forest | 0,1416 | 1,4298 | 3,8% | 0,1434 | 0,0749 | 1,0807 | 0,0771 | 4,3% |
| XGBoost | 0,1451 | 1,4515 | 1,3% | 0,1471 | 0,0785 | 1,0948 | 0,0618 | 2,3% |
| LightGBM | 0,1476 | 1,4545 | -0,4% | 0,1496 | 0,0797 | 1,1071 | -0,0250 | 0,4% |
| R1 – Reversão (nível) | 0,1588 | 1,3949 | -8,0% | 0,1608 | 0,0795 | 1,1111 | -0,4551 | -9,6% |
| R2 – Reversão com prejuízo | 0,1543 | 1,4470 | -4,9% | 0,1562 | 0,0732 | 1,1261 | -0,2614 | -6,5% |
| L1 – Ridge | 0,1548 | 1,3800 | -5,2% | 0,1567 | 0,0764 | 1,0431 | 0,1471 | -6,4% |
| L2 – Lasso | 0,1508 | 1,4142 | -2,5% | 0,1529 | 0,0835 | 1,0819 | 0,0214 | -1,5% |
| L3 – Elastic Net | 0,1507 | 1,4262 | -2,5% | 0,1528 | 0,0834 | 1,0902 | 0,0083 | -1,4% |
| Q1 – Mediana (L1) | 0,1434 | 1,4019 | 2,5% | 0,1451 | 0,0694 | 1,0781 | 0,0086 | 1,7% |

### ΔEBITDA/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,1151 | 1,3675 | 0,0% | 0,1176 | 0,0794 | 0,8425 | -0,0066 | 0,0% |
| Média histórica | 0,1227 | 1,3663 | -6,6% | 0,1252 | 0,0818 | 0,8479 | -0,1234 | -7,9% |
| OLS | 0,1168 | 1,3048 | -1,4% | 0,1194 | 0,0812 | 0,8046 | 0,0552 | -1,7% |
| Random Forest | 0,1097 | 1,3600 | 4,7% | 0,1122 | 0,0788 | 0,8307 | 0,0913 | 5,8% |
| XGBoost | 0,1113 | 1,3637 | 3,4% | 0,1137 | 0,0800 | 0,8347 | 0,0662 | 4,5% |
| LightGBM | 0,1106 | 1,3573 | 4,0% | 0,1131 | 0,0802 | 0,8308 | 0,0734 | 5,2% |
| R1 – Reversão (nível) | 0,1241 | 1,3300 | -7,8% | 0,1270 | 0,0862 | 0,8216 | 0,0020 | -8,7% |
| R2 – Reversão com prejuízo | 0,1180 | 1,3340 | -2,5% | 0,1206 | 0,0824 | 0,8208 | 0,0525 | -2,4% |
| L1 – Ridge | 0,1209 | 1,3033 | -5,0% | 0,1236 | 0,0840 | 0,8067 | 0,0045 | -5,6% |
| L2 – Lasso | 0,1178 | 1,3398 | -2,3% | 0,1206 | 0,0925 | 0,8259 | 0,0238 | 0,7% |
| L3 – Elastic Net | 0,1176 | 1,3385 | -2,1% | 0,1204 | 0,0921 | 0,8251 | 0,0251 | 0,7% |
| Q1 – Mediana (L1) | 0,1093 | 1,3176 | 5,1% | 0,1116 | 0,0762 | 0,8099 | 0,0801 | 5,3% |

### FCL/AT

| Modelo | MAE pool | RMSE pool | Ganho MAE vs. Naïve | MAE (média rodadas) | dp MAE | RMSE (média rodadas) | R²oos (média rodadas) | Skill MAE (média rodadas) |
|---|---|---|---|---|---|---|---|---|
| Naïve | 0,0988 | 0,5790 | 0,0% | 0,0991 | 0,0331 | 0,3441 | -0,0768 | 0,0% |
| Média histórica | 0,0997 | 0,5782 | -0,9% | 0,0999 | 0,0334 | 0,3389 | 0,0550 | -1,2% |
| OLS | 0,0928 | 0,5763 | 6,1% | 0,0931 | 0,0364 | 0,3325 | 0,1401 | 7,1% |
| Random Forest | 0,0889 | 0,5756 | 10,0% | 0,0890 | 0,0348 | 0,3294 | 0,1766 | 11,2% |
| XGBoost | 0,0902 | 0,5755 | 8,7% | 0,0903 | 0,0350 | 0,3288 | 0,1790 | 9,9% |
| LightGBM | 0,0903 | 0,5760 | 8,6% | 0,0905 | 0,0355 | 0,3299 | 0,1716 | 9,8% |
| R1 – Reversão (nível) | 0,0940 | 0,5764 | 4,9% | 0,0942 | 0,0367 | 0,3347 | 0,1173 | 6,0% |
| R2 – Reversão com prejuízo | 0,0926 | 0,5764 | 6,2% | 0,0929 | 0,0357 | 0,3341 | 0,1208 | 7,2% |
| L1 – Ridge | 0,0917 | 0,5764 | 7,2% | 0,0920 | 0,0350 | 0,3334 | 0,1224 | 8,0% |
| L2 – Lasso | 0,0907 | 0,5755 | 8,1% | 0,0910 | 0,0349 | 0,3314 | 0,1521 | 9,1% |
| L3 – Elastic Net | 0,0907 | 0,5755 | 8,2% | 0,0910 | 0,0349 | 0,3315 | 0,1509 | 9,1% |
| Q1 – Mediana (L1) | 0,0890 | 0,5755 | 9,9% | 0,0892 | 0,0353 | 0,3309 | 0,1616 | 11,1% |

### Melhor benchmark simples (menor MAE pool entre Naïve, R1, R2, OLS, L1, L2, L3, Q1) — y bruto

| Alvo | Melhor benchmark simples | MAE benchmark | MAE RF | Ganho de MAE do RF sobre o benchmark |
|---|---|---|---|---|
| ΔLL/AT | Q1 – Mediana (L1) | 0,1434 | 0,1416 | 1,3% |
| ΔEBITDA/AT | Q1 – Mediana (L1) | 0,1093 | 0,1097 | -0,4% |
| FCL/AT | Q1 – Mediana (L1) | 0,0890 | 0,0889 | 0,1% |

### Testes contra o melhor benchmark simples — y bruto

Diferença média de perdas por observação (modelo − benchmark; negativo = modelo melhor). p (a): EP clusterizados por empresa; p (d): teste t sobre as 9 médias anuais (8 g.l.).

| Alvo | Benchmark | Modelo | Perda | Dif. média | p (a) empresa | p (d) médias anuais |
|---|---|---|---|---|---|---|
| ΔLL/AT | Q1 – Mediana (L1) | Random Forest | absoluta | -0,00184 | 0,470 | 0,460 |
| ΔLL/AT | Q1 – Mediana (L1) | Random Forest | quadratica | +0,07907 | 0,271 | 0,288 |
| ΔLL/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00175 | 0,506 | 0,608 |
| ΔLL/AT | Q1 – Mediana (L1) | XGBoost | quadratica | +0,14149 | 0,281 | 0,302 |
| ΔLL/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00421 | 0,053 | 0,290 |
| ΔLL/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,15042 | 0,221 | 0,246 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | Random Forest | absoluta | +0,00046 | 0,752 | 0,711 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | Random Forest | quadratica | +0,11347 | 0,322 | 0,350 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00200 | 0,192 | 0,196 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | XGBoost | quadratica | +0,12346 | 0,287 | 0,310 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00133 | 0,457 | 0,430 |
| ΔEBITDA/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,10605 | 0,352 | 0,379 |
| FCL/AT | Q1 – Mediana (L1) | Random Forest | absoluta | -0,00011 | 0,846 | 0,850 |
| FCL/AT | Q1 – Mediana (L1) | Random Forest | quadratica | +0,00006 | 0,957 | 0,932 |
| FCL/AT | Q1 – Mediana (L1) | XGBoost | absoluta | +0,00121 | 0,074 | 0,424 |
| FCL/AT | Q1 – Mediana (L1) | XGBoost | quadratica | -0,00004 | 0,977 | 0,981 |
| FCL/AT | Q1 – Mediana (L1) | LightGBM | absoluta | +0,00129 | 0,075 | 0,287 |
| FCL/AT | Q1 – Mediana (L1) | LightGBM | quadratica | +0,00063 | 0,693 | 0,737 |

Tempo de execução: 2187.2 s.
