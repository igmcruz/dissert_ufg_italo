# Avaliação das previsões da v10 contra a variável dependente bruta

Data: 08/11/2026 14:24. **A avaliação usa o y bruto (sem winsorização)**; as previsões são as mesmas de `resultados_v10/tabelas/previsoes_<alvo>.csv` (nenhum modelo foi retreinado).

## Travas

- **Trava 1** (winsorização do pipeline aplicada ao y bruto reproduz a coluna `y`): APROVADA — diferença máxima 4.4e-16 (tolerância 1e-9); chaves sem correspondência: 0.
- **Trava 2** (MAE contra y winsorizado reproduz `metricas_<alvo>.csv`, pooled): APROVADA — diferença máxima 7.2e-12 (tolerância 5e-4).

## Métricas empilhadas com y bruto (passo 5)

| Alvo | Modelo | n | MAE | RMSE | Ganho de MAE vs. Naïve | Ganho de RMSE vs. Naïve |
|---|---|---|---|---|---|---|
| ΔLL/AT | Naïve | 3241 | 0,1471 | 1,4537 | 0,0% | 0,0% |
| ΔLL/AT | Média histórica | 3241 | 0,1602 | 1,5371 | -9,0% | -5,7% |
| ΔLL/AT | OLS | 3241 | 0,1656 | 1,4041 | -12,6% | 3,4% |
| ΔLL/AT | Random Forest | 3241 | 0,1416 | 1,4298 | 3,8% | 1,6% |
| ΔLL/AT | XGBoost | 3241 | 0,1451 | 1,4515 | 1,3% | 0,2% |
| ΔLL/AT | LightGBM | 3241 | 0,1476 | 1,4545 | -0,4% | -0,1% |
| ΔEBITDA/AT | Naïve | 3053 | 0,1151 | 1,3675 | 0,0% | 0,0% |
| ΔEBITDA/AT | Média histórica | 3053 | 0,1227 | 1,3663 | -6,6% | 0,1% |
| ΔEBITDA/AT | OLS | 3053 | 0,1168 | 1,3048 | -1,4% | 4,6% |
| ΔEBITDA/AT | Random Forest | 3053 | 0,1097 | 1,3600 | 4,7% | 0,5% |
| ΔEBITDA/AT | XGBoost | 3053 | 0,1113 | 1,3637 | 3,4% | 0,3% |
| ΔEBITDA/AT | LightGBM | 3053 | 0,1106 | 1,3573 | 4,0% | 0,7% |
| FCL/AT | Naïve | 3110 | 0,0988 | 0,5790 | 0,0% | 0,0% |
| FCL/AT | Média histórica | 3110 | 0,0997 | 0,5782 | -0,9% | 0,1% |
| FCL/AT | OLS | 3110 | 0,0928 | 0,5763 | 6,1% | 0,5% |
| FCL/AT | Random Forest | 3110 | 0,0889 | 0,5756 | 10,0% | 0,6% |
| FCL/AT | XGBoost | 3110 | 0,0902 | 0,5755 | 8,7% | 0,6% |
| FCL/AT | LightGBM | 3110 | 0,0903 | 0,5760 | 8,6% | 0,5% |

## Testes de diferença de perdas com y bruto (passo 6)

Diferença média da perda por observação (modelo − referência; negativo = modelo melhor), OLS na constante, EP clusterizados por empresa; p-valor entre parênteses.

| Alvo | Referência | Modelo | Perda absoluta | Perda quadrática |
|---|---|---|---|---|
| ΔLL/AT | Naïve | Média histórica | +0,01316 (<0,001) | +0,24955 (0,310) |
| ΔLL/AT | Naïve | OLS | +0,01848 (<0,001) | -0,14176 (0,217) |
| ΔLL/AT | Naïve | Random Forest | -0,00552 (<0,001) | -0,06892 (0,165) |
| ΔLL/AT | Naïve | XGBoost | -0,00192 (0,223) | -0,00650 (0,754) |
| ΔLL/AT | Naïve | LightGBM | +0,00053 (0,711) | +0,00244 (0,822) |
| ΔLL/AT | OLS | Naïve | -0,01848 (<0,001) | +0,14176 (0,217) |
| ΔLL/AT | OLS | Média histórica | -0,00532 (0,247) | +0,39131 (0,275) |
| ΔLL/AT | OLS | Random Forest | -0,02400 (<0,001) | +0,07284 (0,269) |
| ΔLL/AT | OLS | XGBoost | -0,02041 (<0,001) | +0,13526 (0,291) |
| ΔLL/AT | OLS | LightGBM | -0,01795 (<0,001) | +0,14420 (0,230) |
| ΔEBITDA/AT | Naïve | Média histórica | +0,00756 (<0,001) | -0,00325 (0,643) |
| ΔEBITDA/AT | Naïve | OLS | +0,00165 (0,439) | -0,16751 (0,281) |
| ΔEBITDA/AT | Naïve | Random Forest | -0,00543 (<0,001) | -0,02028 (0,051) |
| ΔEBITDA/AT | Naïve | XGBoost | -0,00390 (<0,001) | -0,01029 (0,123) |
| ΔEBITDA/AT | Naïve | LightGBM | -0,00456 (0,002) | -0,02770 (0,121) |
| ΔEBITDA/AT | OLS | Naïve | -0,00165 (0,439) | +0,16751 (0,281) |
| ΔEBITDA/AT | OLS | Média histórica | +0,00591 (0,024) | +0,16426 (0,272) |
| ΔEBITDA/AT | OLS | Random Forest | -0,00708 (<0,001) | +0,14724 (0,319) |
| ΔEBITDA/AT | OLS | XGBoost | -0,00555 (0,008) | +0,15722 (0,292) |
| ΔEBITDA/AT | OLS | LightGBM | -0,00621 (0,005) | +0,13981 (0,341) |
| FCL/AT | Naïve | Média histórica | +0,00091 (0,666) | -0,00087 (0,589) |
| FCL/AT | Naïve | OLS | -0,00602 (0,001) | -0,00305 (0,074) |
| FCL/AT | Naïve | Random Forest | -0,00993 (<0,001) | -0,00395 (0,009) |
| FCL/AT | Naïve | XGBoost | -0,00860 (<0,001) | -0,00405 (0,005) |
| FCL/AT | Naïve | LightGBM | -0,00852 (<0,001) | -0,00338 (0,030) |
| FCL/AT | OLS | Naïve | +0,00602 (0,001) | +0,00305 (0,074) |
| FCL/AT | OLS | Média histórica | +0,00693 (<0,001) | +0,00217 (0,130) |
| FCL/AT | OLS | Random Forest | -0,00391 (<0,001) | -0,00090 (0,270) |
| FCL/AT | OLS | XGBoost | -0,00259 (<0,001) | -0,00101 (0,370) |
| FCL/AT | OLS | LightGBM | -0,00250 (0,002) | -0,00034 (0,776) |

## Diagnóstico: observações alteradas pela winsorização (passo 7)

| Alvo | n previsões | Alteradas (n) | Alteradas (%) | MAE Naïve (alteradas) | MAE RF (alteradas) | Ganho RF (alteradas) | MAE Naïve (não alteradas) | MAE RF (não alteradas) | Ganho RF (não alteradas) |
|---|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | 3241 | 108 | 3,3% | 2,6515 | 2,5292 | 4,6% | 0,0607 | 0,0592 | 2,5% |
| ΔEBITDA/AT | 3053 | 92 | 3,0% | 2,0054 | 1,9219 | 4,2% | 0,0564 | 0,0534 | 5,3% |
| FCL/AT | 3110 | 115 | 3,7% | 0,7360 | 0,8035 | -9,2% | 0,0743 | 0,0614 | 17,4% |

Tempo de execução: 5.8 s.
