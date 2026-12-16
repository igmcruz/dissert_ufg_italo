# Resultados v10 — correções da banca

Gerado automaticamente por `gerar_md.py` a partir de `resultados_v10/tabelas/`. Cada número aqui tem origem em um CSV do pipeline `pipeline_v10.py`.

![Fluxograma do método](figuras/fluxograma_metodo.png)

## 1. Amostra

| Etapa | Obs. empresa-ano | Empresas |
|---|---|---|
| Empresas-ano possíveis 2011–2024 (todas as empresas da planilha) | 8540 | 610 |
| Com ativo total e lucro líquido em t | 6107 | 587 |
| Excluídas as financeiras e fundos | 5560 | 538 |
| Ativo total ≥ R$ 10 milhões | 5250 | 518 |
| Com dados de t−1 (defasagens) | 5110 | 513 |
| Amostra final com ΔLL/AT em t+1 | 4953 | 496 |
| Amostra final com ΔEBITDA/AT em t+1 | 4649 | 470 |
| Amostra final com FCL/AT em t+1 | 4737 | 479 |

- `mediana Receita2010/Receita2011: 900.589`
- `empresas sem observacao em 2024 (saida/cancelamento): 146 de 513`
- `diagnostico variavel original: {'obs': 4948, 'LL_t_negativo_%': np.float64(30.45675020210186), 'troca_de_sinal_%': np.float64(17.946645109135005), 'abs_var_maior_100pct_%': np.float64(33.16491511721908), 'abs_LL_t_menor_1pct_AT_%': np.float64(11.317704122877931), 'Y_PCT_min': np.float64(-1110.1849315068494), 'Y_PCT_max': np.float64(1006.7)}`

## 2. Estatística descritiva das variáveis dependentes

| Variavel | n | media | dp | p1 | mediana | p99 | min | max |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | 4953 | 0.0174 | 1.6404 | -0.6040 | 0.0031 | 0.7696 | -78.7468 | 54.9496 |
| ΔEBITDA/AT | 4649 | 0.0446 | 1.1210 | -0.4019 | 0.0120 | 0.7020 | -4.5103 | 54.4281 |
| FCL/AT | 4737 | 0.0108 | 0.4843 | -0.6310 | 0.0160 | 0.3490 | -4.1274 | 30.6095 |
| ΔLL/|LL| (v9) | 4948 | -0.0642 | 31.5306 | -24.1713 | 0.0595 | 19.9780 | -1110.1849 | 1006.7000 |

![Distribuição das variáveis dependentes](figuras/distribuicao_alvos.png)

## 3. QP1 — Desempenho preditivo fora da amostra (cenário principal: winsorização 1%/99% no treino)

MAE, RMSE, R²oos e skill = médias das 9 rodadas (dp = desvio-padrão entre rodadas); _pool = todas as previsões empilhadas. Skill = 1 − erro do modelo / erro do Naïve.

### ΔLL/AT

| Modelo | MAE | MAE_dp | RMSE | RMSE_dp | R2_OOS | Skill_MAE | Skill_MSE | MAE_pool | RMSE_pool | R2_OOS_pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0.0763 | 0.0098 | 0.1685 | 0.0445 | 0.0051 | 0.0000 | 0.0000 | 0.0763 | 0.1729 | 0.0081 |
| Média histórica | 0.0896 | 0.0160 | 0.2299 | 0.1612 | -0.9160 | -0.1753 | -0.9414 | 0.0894 | 0.2705 | -1.4295 |
| OLS | 0.0967 | 0.0233 | 0.1714 | 0.0287 | -0.1888 | -0.2728 | -0.1955 | 0.0961 | 0.1730 | 0.0062 |
| Random Forest | 0.0707 | 0.0099 | 0.1449 | 0.0345 | 0.1869 | 0.0729 | 0.1819 | 0.0708 | 0.1485 | 0.2676 |
| XGBoost | 0.0753 | 0.0154 | 0.1705 | 0.0622 | -0.0449 | 0.0199 | -0.0521 | 0.0752 | 0.1796 | -0.0703 |
| LightGBM | 0.0779 | 0.0134 | 0.1732 | 0.0488 | -0.1850 | -0.0198 | -0.1935 | 0.0778 | 0.1787 | -0.0602 |

### ΔEBITDA/AT

| Modelo | MAE | MAE_dp | RMSE | RMSE_dp | R2_OOS | Skill_MAE | Skill_MSE | MAE_pool | RMSE_pool | R2_OOS_pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0.0655 | 0.0108 | 0.1187 | 0.0247 | -0.0273 | 0.0000 | 0.0000 | 0.0655 | 0.1204 | -0.0285 |
| Média histórica | 0.0731 | 0.0109 | 0.1358 | 0.0278 | -0.3607 | -0.1195 | -0.3226 | 0.0731 | 0.1377 | -0.3444 |
| OLS | 0.0700 | 0.0134 | 0.1213 | 0.0373 | -0.0568 | -0.0695 | -0.0285 | 0.0697 | 0.1252 | -0.1120 |
| Random Forest | 0.0601 | 0.0102 | 0.1062 | 0.0243 | 0.1740 | 0.0830 | 0.1954 | 0.0601 | 0.1082 | 0.1688 |
| XGBoost | 0.0622 | 0.0097 | 0.1123 | 0.0217 | 0.0663 | 0.0498 | 0.0926 | 0.0621 | 0.1136 | 0.0852 |
| LightGBM | 0.0622 | 0.0098 | 0.1182 | 0.0338 | -0.1070 | 0.0470 | -0.0709 | 0.0621 | 0.1212 | -0.0428 |

### FCL/AT

| Modelo | MAE | MAE_dp | RMSE | RMSE_dp | R2_OOS | Skill_MAE | Skill_MSE | MAE_pool | RMSE_pool | R2_OOS_pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Naïve | 0.0801 | 0.0116 | 0.1300 | 0.0198 | -0.2491 | 0.0000 | 0.0000 | 0.0802 | 0.1313 | -0.1782 |
| Média histórica | 0.0790 | 0.0095 | 0.1186 | 0.0194 | 0.0082 | 0.0075 | 0.1413 | 0.0792 | 0.1204 | 0.0095 |
| OLS | 0.0722 | 0.0114 | 0.1070 | 0.0191 | 0.1883 | 0.0974 | 0.3071 | 0.0723 | 0.1087 | 0.1930 |
| Random Forest | 0.0681 | 0.0122 | 0.1042 | 0.0193 | 0.2363 | 0.1494 | 0.3393 | 0.0684 | 0.1062 | 0.2302 |
| XGBoost | 0.0695 | 0.0135 | 0.1052 | 0.0200 | 0.2225 | 0.1337 | 0.3288 | 0.0699 | 0.1073 | 0.2140 |
| LightGBM | 0.0696 | 0.0120 | 0.1057 | 0.0190 | 0.2134 | 0.1311 | 0.3216 | 0.0699 | 0.1075 | 0.2105 |

![MAE por rodada](figuras/mae_por_rodada.png)

![Ganho sobre o Naïve](figuras/skill_vs_naive.png)

### Testes de diferença de perdas (EP clusterizados por empresa; diferença < 0 = modelo melhor que a referência)

| Alvo | Referencia | Modelo | Perda | Dif_media | t | p_valor |
|---|---|---|---|---|---|---|
| ΔLL/AT | OLS | Naïve | quadratica | -0.00006 | -0.01 | 0.990 |
| ΔLL/AT | OLS | Naïve | absoluta | -0.01987 | -9.17 | 0.000 |
| ΔLL/AT | OLS | Média histórica | quadratica | 0.04325 | 1.05 | 0.295 |
| ΔLL/AT | OLS | Média histórica | absoluta | -0.00671 | -1.51 | 0.131 |
| ΔLL/AT | OLS | Random Forest | quadratica | -0.00787 | -4.05 | 0.000 |
| ΔLL/AT | OLS | Random Forest | absoluta | -0.02537 | -12.84 | 0.000 |
| ΔLL/AT | OLS | XGBoost | quadratica | 0.00231 | 0.34 | 0.737 |
| ΔLL/AT | OLS | XGBoost | absoluta | -0.02095 | -8.31 | 0.000 |
| ΔLL/AT | OLS | LightGBM | quadratica | 0.00200 | 0.30 | 0.767 |
| ΔLL/AT | OLS | LightGBM | absoluta | -0.01833 | -7.26 | 0.000 |
| ΔLL/AT | Naïve | Média histórica | quadratica | 0.04331 | 1.17 | 0.241 |
| ΔLL/AT | Naïve | Média histórica | absoluta | 0.01316 | 4.31 | 0.000 |
| ΔLL/AT | Naïve | OLS | quadratica | 0.00006 | 0.01 | 0.990 |
| ΔLL/AT | Naïve | OLS | absoluta | 0.01987 | 9.17 | 0.000 |
| ΔLL/AT | Naïve | Random Forest | quadratica | -0.00782 | -2.29 | 0.022 |
| ΔLL/AT | Naïve | Random Forest | absoluta | -0.00550 | -4.13 | 0.000 |
| ΔLL/AT | Naïve | XGBoost | quadratica | 0.00236 | 0.62 | 0.534 |
| ΔLL/AT | Naïve | XGBoost | absoluta | -0.00108 | -0.71 | 0.478 |
| ΔLL/AT | Naïve | LightGBM | quadratica | 0.00206 | 0.56 | 0.574 |
| ΔLL/AT | Naïve | LightGBM | absoluta | 0.00155 | 1.10 | 0.271 |
| ΔEBITDA/AT | OLS | Naïve | quadratica | -0.00118 | -0.73 | 0.467 |
| ΔEBITDA/AT | OLS | Naïve | absoluta | -0.00416 | -3.28 | 0.001 |
| ΔEBITDA/AT | OLS | Média histórica | quadratica | 0.00328 | 1.17 | 0.244 |
| ΔEBITDA/AT | OLS | Média histórica | absoluta | 0.00340 | 1.67 | 0.094 |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | -0.00396 | -2.09 | 0.036 |
| ΔEBITDA/AT | OLS | Random Forest | absoluta | -0.00957 | -7.66 | 0.000 |
| ΔEBITDA/AT | OLS | XGBoost | quadratica | -0.00278 | -1.47 | 0.140 |
| ΔEBITDA/AT | OLS | XGBoost | absoluta | -0.00759 | -5.96 | 0.000 |
| ΔEBITDA/AT | OLS | LightGBM | quadratica | -0.00098 | -0.35 | 0.724 |
| ΔEBITDA/AT | OLS | LightGBM | absoluta | -0.00760 | -4.95 | 0.000 |
| ΔEBITDA/AT | Naïve | Média histórica | quadratica | 0.00445 | 2.44 | 0.015 |
| ΔEBITDA/AT | Naïve | Média histórica | absoluta | 0.00756 | 5.68 | 0.000 |
| ΔEBITDA/AT | Naïve | OLS | quadratica | 0.00118 | 0.73 | 0.467 |
| ΔEBITDA/AT | Naïve | OLS | absoluta | 0.00416 | 3.28 | 0.001 |
| ΔEBITDA/AT | Naïve | Random Forest | quadratica | -0.00278 | -3.32 | 0.001 |
| ΔEBITDA/AT | Naïve | Random Forest | absoluta | -0.00542 | -5.88 | 0.000 |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | -0.00160 | -2.68 | 0.007 |
| ΔEBITDA/AT | Naïve | XGBoost | absoluta | -0.00343 | -4.79 | 0.000 |
| ΔEBITDA/AT | Naïve | LightGBM | quadratica | 0.00020 | 0.10 | 0.922 |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | -0.00344 | -2.85 | 0.004 |
| FCL/AT | OLS | Naïve | quadratica | 0.00543 | 5.62 | 0.000 |
| FCL/AT | OLS | Naïve | absoluta | 0.00791 | 5.17 | 0.000 |
| FCL/AT | OLS | Média histórica | quadratica | 0.00269 | 3.26 | 0.001 |
| FCL/AT | OLS | Média histórica | absoluta | 0.00693 | 3.82 | 0.000 |
| FCL/AT | OLS | Random Forest | quadratica | -0.00054 | -2.75 | 0.006 |
| FCL/AT | OLS | Random Forest | absoluta | -0.00387 | -5.70 | 0.000 |
| FCL/AT | OLS | XGBoost | quadratica | -0.00031 | -1.33 | 0.183 |
| FCL/AT | OLS | XGBoost | absoluta | -0.00243 | -3.37 | 0.001 |
| FCL/AT | OLS | LightGBM | quadratica | -0.00026 | -1.11 | 0.267 |
| FCL/AT | OLS | LightGBM | absoluta | -0.00244 | -3.13 | 0.002 |
| FCL/AT | Naïve | Média histórica | quadratica | -0.00275 | -2.23 | 0.026 |
| FCL/AT | Naïve | Média histórica | absoluta | -0.00098 | -0.47 | 0.635 |
| FCL/AT | Naïve | OLS | quadratica | -0.00543 | -5.62 | 0.000 |
| FCL/AT | Naïve | OLS | absoluta | -0.00791 | -5.17 | 0.000 |
| FCL/AT | Naïve | Random Forest | quadratica | -0.00598 | -6.05 | 0.000 |
| FCL/AT | Naïve | Random Forest | absoluta | -0.01178 | -8.12 | 0.000 |
| FCL/AT | Naïve | XGBoost | quadratica | -0.00574 | -5.80 | 0.000 |
| FCL/AT | Naïve | XGBoost | absoluta | -0.01034 | -6.94 | 0.000 |
| FCL/AT | Naïve | LightGBM | quadratica | -0.00569 | -5.83 | 0.000 |
| FCL/AT | Naïve | LightGBM | absoluta | -0.01036 | -6.96 | 0.000 |

## 4. Condições de fronteira (MAE das previsões fora da amostra)

### Período

| Alvo | Grupo | n | Naïve | Média histórica | OLS | Random Forest | XGBoost | LightGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Pré-COVID (2017–2019) | 1041 | 0.0756 | 0.0978 | 0.1224 | 0.0703 | 0.0782 | 0.0837 |
| ΔLL/AT | COVID (2020–2021) | 742 | 0.0866 | 0.0932 | 0.0925 | 0.0819 | 0.0868 | 0.0873 |
| ΔLL/AT | Pós-COVID (2022–2025) | 1458 | 0.0714 | 0.0815 | 0.0792 | 0.0654 | 0.0671 | 0.0688 |
| ΔEBITDA/AT | Pré-COVID (2017–2019) | 963 | 0.0647 | 0.0742 | 0.0794 | 0.0604 | 0.0636 | 0.0662 |
| ΔEBITDA/AT | COVID (2020–2021) | 687 | 0.0804 | 0.0859 | 0.0826 | 0.0735 | 0.0751 | 0.0734 |
| ΔEBITDA/AT | Pós-COVID (2022–2025) | 1403 | 0.0588 | 0.0661 | 0.0567 | 0.0534 | 0.0547 | 0.0537 |
| FCL/AT | Pré-COVID (2017–2019) | 987 | 0.0784 | 0.0724 | 0.0705 | 0.0615 | 0.0622 | 0.0637 |
| FCL/AT | COVID (2020–2021) | 714 | 0.0895 | 0.0904 | 0.0852 | 0.0836 | 0.0847 | 0.0842 |
| FCL/AT | Pós-COVID (2022–2025) | 1409 | 0.0768 | 0.0783 | 0.0670 | 0.0656 | 0.0677 | 0.0670 |

### Segmento de listagem

| Alvo | Grupo | n | Naïve | Média histórica | OLS | Random Forest | XGBoost | LightGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | N1/Tradicional/Outros | 1517 | 0.0931 | 0.1052 | 0.1122 | 0.0856 | 0.0917 | 0.0956 |
| ΔLL/AT | NM/N2 | 1724 | 0.0614 | 0.0755 | 0.0820 | 0.0577 | 0.0606 | 0.0622 |
| ΔEBITDA/AT | N1/Tradicional/Outros | 1374 | 0.0698 | 0.0801 | 0.0731 | 0.0644 | 0.0677 | 0.0681 |
| ΔEBITDA/AT | NM/N2 | 1679 | 0.0620 | 0.0673 | 0.0669 | 0.0566 | 0.0575 | 0.0572 |
| FCL/AT | N1/Tradicional/Outros | 1420 | 0.0824 | 0.0769 | 0.0739 | 0.0693 | 0.0708 | 0.0704 |
| FCL/AT | NM/N2 | 1690 | 0.0784 | 0.0812 | 0.0710 | 0.0677 | 0.0691 | 0.0694 |

### Lucro × prejuízo em t

| Alvo | Grupo | n | Naïve | Média histórica | OLS | Random Forest | XGBoost | LightGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Lucro em t | 2289 | 0.0509 | 0.0586 | 0.0749 | 0.0502 | 0.0537 | 0.0545 |
| ΔLL/AT | Prejuízo em t | 952 | 0.1373 | 0.1636 | 0.1472 | 0.1201 | 0.1268 | 0.1339 |
| ΔEBITDA/AT | Lucro em t | 2173 | 0.0532 | 0.0586 | 0.0589 | 0.0504 | 0.0510 | 0.0510 |
| ΔEBITDA/AT | Prejuízo em t | 880 | 0.0960 | 0.1088 | 0.0963 | 0.0840 | 0.0894 | 0.0896 |
| FCL/AT | Lucro em t | 2200 | 0.0771 | 0.0764 | 0.0704 | 0.0676 | 0.0688 | 0.0679 |
| FCL/AT | Prejuízo em t | 910 | 0.0879 | 0.0861 | 0.0768 | 0.0706 | 0.0724 | 0.0745 |

### Setor

| Alvo | Grupo | n | Naïve | Média histórica | OLS | Random Forest | XGBoost | LightGBM |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Comércio | 300 | 0.0615 | 0.0748 | 0.0782 | 0.0582 | 0.0562 | 0.0609 |
| ΔLL/AT | Construção | 288 | 0.0841 | 0.0940 | 0.1083 | 0.0784 | 0.0826 | 0.0905 |
| ΔLL/AT | Demais setores | 1021 | 0.1023 | 0.1268 | 0.1196 | 0.0938 | 0.1030 | 0.1018 |
| ΔLL/AT | Energia Elétrica | 475 | 0.0342 | 0.0394 | 0.0546 | 0.0339 | 0.0370 | 0.0383 |
| ΔLL/AT | Outros | 784 | 0.0703 | 0.0788 | 0.0936 | 0.0642 | 0.0691 | 0.0742 |
| ΔLL/AT | Textil | 176 | 0.0933 | 0.0979 | 0.0993 | 0.0915 | 0.0862 | 0.0933 |
| ΔLL/AT | Transporte Serviç | 197 | 0.0620 | 0.0664 | 0.0912 | 0.0556 | 0.0553 | 0.0563 |
| ΔEBITDA/AT | Comércio | 280 | 0.0644 | 0.0698 | 0.0634 | 0.0544 | 0.0608 | 0.0694 |
| ΔEBITDA/AT | Construção | 284 | 0.0684 | 0.0743 | 0.0721 | 0.0640 | 0.0650 | 0.0645 |
| ΔEBITDA/AT | Demais setores | 936 | 0.0780 | 0.0917 | 0.0845 | 0.0723 | 0.0751 | 0.0734 |
| ΔEBITDA/AT | Energia Elétrica | 458 | 0.0367 | 0.0392 | 0.0391 | 0.0340 | 0.0345 | 0.0338 |
| ΔEBITDA/AT | Outros | 742 | 0.0688 | 0.0749 | 0.0736 | 0.0636 | 0.0644 | 0.0643 |
| ΔEBITDA/AT | Textil | 167 | 0.0598 | 0.0648 | 0.0662 | 0.0557 | 0.0563 | 0.0570 |
| ΔEBITDA/AT | Transporte Serviç | 186 | 0.0636 | 0.0663 | 0.0639 | 0.0559 | 0.0587 | 0.0561 |
| FCL/AT | Comércio | 288 | 0.0906 | 0.0874 | 0.0779 | 0.0742 | 0.0764 | 0.0770 |
| FCL/AT | Construção | 286 | 0.0745 | 0.0783 | 0.0673 | 0.0637 | 0.0679 | 0.0677 |
| FCL/AT | Demais setores | 952 | 0.0795 | 0.0758 | 0.0694 | 0.0687 | 0.0698 | 0.0700 |
| FCL/AT | Energia Elétrica | 473 | 0.0742 | 0.0730 | 0.0672 | 0.0619 | 0.0624 | 0.0603 |
| FCL/AT | Outros | 758 | 0.0838 | 0.0840 | 0.0780 | 0.0716 | 0.0732 | 0.0732 |
| FCL/AT | Textil | 166 | 0.0860 | 0.0596 | 0.0688 | 0.0638 | 0.0636 | 0.0646 |
| FCL/AT | Transporte Serviç | 187 | 0.0720 | 0.0995 | 0.0787 | 0.0730 | 0.0741 | 0.0766 |

## 5. Sensibilidade ao tratamento de valores extremos (previsões empilhadas)

| Alvo | Cenario | Modelo | n | MAE | RMSE | R2_OOS |
|---|---|---|---|---|---|---|
| FCL/AT | sem_tratamento | Naïve | 3110 | 0.1106 | 0.8431 | -1.1213 |
| FCL/AT | sem_tratamento | Média histórica | 3110 | 0.1062 | 0.5850 | -0.0214 |
| FCL/AT | sem_tratamento | OLS | 3110 | 0.1049 | 0.5870 | -0.0285 |
| FCL/AT | sem_tratamento | Random Forest | 3110 | 0.0953 | 0.5790 | -0.0004 |
| FCL/AT | sem_tratamento | XGBoost | 3110 | 0.0997 | 0.5813 | -0.0085 |
| FCL/AT | sem_tratamento | LightGBM | 3110 | 0.0995 | 0.5798 | -0.0033 |
| FCL/AT | winsor_1_99 | Naïve | 3110 | 0.0802 | 0.1313 | -0.1782 |
| FCL/AT | winsor_1_99 | Média histórica | 3110 | 0.0792 | 0.1204 | 0.0095 |
| FCL/AT | winsor_1_99 | OLS | 3110 | 0.0723 | 0.1087 | 0.1930 |
| FCL/AT | winsor_1_99 | Random Forest | 3110 | 0.0684 | 0.1062 | 0.2302 |
| FCL/AT | winsor_1_99 | XGBoost | 3110 | 0.0699 | 0.1073 | 0.2140 |
| FCL/AT | winsor_1_99 | LightGBM | 3110 | 0.0699 | 0.1075 | 0.2105 |
| FCL/AT | winsor_5_95_iqr | Naïve | 2961 | 0.0598 | 0.0829 | -0.2165 |
| FCL/AT | winsor_5_95_iqr | Média histórica | 2961 | 0.0561 | 0.0732 | 0.0521 |
| FCL/AT | winsor_5_95_iqr | OLS | 2961 | 0.0515 | 0.0669 | 0.2083 |
| FCL/AT | winsor_5_95_iqr | Random Forest | 2961 | 0.0498 | 0.0657 | 0.2355 |
| FCL/AT | winsor_5_95_iqr | XGBoost | 2961 | 0.0499 | 0.0657 | 0.2375 |
| FCL/AT | winsor_5_95_iqr | LightGBM | 2961 | 0.0498 | 0.0657 | 0.2370 |
| ΔEBITDA/AT | sem_tratamento | Naïve | 3053 | 0.1151 | 1.3675 | -0.0010 |
| ΔEBITDA/AT | sem_tratamento | Média histórica | 3053 | 0.1311 | 1.3783 | -0.0170 |
| ΔEBITDA/AT | sem_tratamento | OLS | 3053 | 0.1762 | 1.2791 | 0.1241 |
| ΔEBITDA/AT | sem_tratamento | Random Forest | 3053 | 0.1223 | 1.3921 | -0.0375 |
| ΔEBITDA/AT | sem_tratamento | XGBoost | 3053 | 0.1251 | 1.3500 | 0.0244 |
| ΔEBITDA/AT | sem_tratamento | LightGBM | 3053 | 0.1284 | 1.3515 | 0.0222 |
| ΔEBITDA/AT | winsor_1_99 | Naïve | 3053 | 0.0655 | 0.1204 | -0.0285 |
| ΔEBITDA/AT | winsor_1_99 | Média histórica | 3053 | 0.0731 | 0.1377 | -0.3444 |
| ΔEBITDA/AT | winsor_1_99 | OLS | 3053 | 0.0697 | 0.1252 | -0.1120 |
| ΔEBITDA/AT | winsor_1_99 | Random Forest | 3053 | 0.0601 | 0.1082 | 0.1688 |
| ΔEBITDA/AT | winsor_1_99 | XGBoost | 3053 | 0.0621 | 0.1136 | 0.0852 |
| ΔEBITDA/AT | winsor_1_99 | LightGBM | 3053 | 0.0621 | 0.1212 | -0.0428 |
| ΔEBITDA/AT | winsor_5_95_iqr | Naïve | 2703 | 0.0372 | 0.0482 | -0.0737 |
| ΔEBITDA/AT | winsor_5_95_iqr | Média histórica | 2703 | 0.0384 | 0.0509 | -0.1949 |
| ΔEBITDA/AT | winsor_5_95_iqr | OLS | 2703 | 0.0346 | 0.0454 | 0.0468 |
| ΔEBITDA/AT | winsor_5_95_iqr | Random Forest | 2703 | 0.0344 | 0.0455 | 0.0462 |
| ΔEBITDA/AT | winsor_5_95_iqr | XGBoost | 2703 | 0.0345 | 0.0456 | 0.0411 |
| ΔEBITDA/AT | winsor_5_95_iqr | LightGBM | 2703 | 0.0346 | 0.0456 | 0.0404 |
| ΔLL/AT | sem_tratamento | Naïve | 3241 | 0.1471 | 1.4537 | 0.0010 |
| ΔLL/AT | sem_tratamento | Média histórica | 3241 | 0.1688 | 1.6415 | -0.2739 |
| ΔLL/AT | sem_tratamento | OLS | 3241 | 0.2142 | 1.3213 | 0.1746 |
| ΔLL/AT | sem_tratamento | Random Forest | 3241 | 0.1695 | 1.4755 | -0.0292 |
| ΔLL/AT | sem_tratamento | XGBoost | 3241 | 0.1868 | 1.5286 | -0.1046 |
| ΔLL/AT | sem_tratamento | LightGBM | 3241 | 0.1970 | 1.4728 | -0.0254 |
| ΔLL/AT | winsor_1_99 | Naïve | 3241 | 0.0763 | 0.1729 | 0.0081 |
| ΔLL/AT | winsor_1_99 | Média histórica | 3241 | 0.0894 | 0.2705 | -1.4295 |
| ΔLL/AT | winsor_1_99 | OLS | 3241 | 0.0961 | 0.1730 | 0.0062 |
| ΔLL/AT | winsor_1_99 | Random Forest | 3241 | 0.0708 | 0.1485 | 0.2676 |
| ΔLL/AT | winsor_1_99 | XGBoost | 3241 | 0.0752 | 0.1796 | -0.0703 |
| ΔLL/AT | winsor_1_99 | LightGBM | 3241 | 0.0778 | 0.1787 | -0.0602 |
| ΔLL/AT | winsor_5_95_iqr | Naïve | 2734 | 0.0322 | 0.0428 | 0.0020 |
| ΔLL/AT | winsor_5_95_iqr | Média histórica | 2734 | 0.0351 | 0.0464 | -0.1775 |
| ΔLL/AT | winsor_5_95_iqr | OLS | 2734 | 0.0319 | 0.0419 | 0.0429 |
| ΔLL/AT | winsor_5_95_iqr | Random Forest | 2734 | 0.0315 | 0.0415 | 0.0613 |
| ΔLL/AT | winsor_5_95_iqr | XGBoost | 2734 | 0.0318 | 0.0418 | 0.0446 |
| ΔLL/AT | winsor_5_95_iqr | LightGBM | 2734 | 0.0318 | 0.0420 | 0.0368 |

## 6. Financeiras × não financeiras (ΔLL/AT; especificação comum com 6 preditores e hiperparâmetros fixos)

| Grupo | Modelo | n | empresas | MAE | RMSE | R2_OOS | Skill_MSE |
|---|---|---|---|---|---|---|---|
| Não financeiras | Naïve | 3241 | 436 | 0.0763 | 0.1729 | 0.0081 | 0.0000 |
| Não financeiras | Média histórica | 3241 | 436 | 0.0894 | 0.2705 | -1.4295 | -0.9414 |
| Não financeiras | OLS | 3241 | 436 | 0.0836 | 0.2350 | -0.8337 | -1.1691 |
| Não financeiras | Random Forest | 3241 | 436 | 0.0787 | 0.2068 | -0.4196 | -0.4493 |
| Não financeiras | XGBoost | 3241 | 436 | 0.0803 | 0.2055 | -0.4015 | -0.4016 |
| Não financeiras | LightGBM | 3241 | 436 | 0.0830 | 0.2110 | -0.4776 | -0.6230 |
| Financeiras | Naïve | 308 | 40 | 0.0283 | 0.0794 | -0.0111 | 0.0000 |
| Financeiras | Média histórica | 308 | 40 | 0.0341 | 0.0916 | -0.3453 | -1.1561 |
| Financeiras | OLS | 308 | 40 | 0.0342 | 0.0809 | -0.0515 | -0.3321 |
| Financeiras | Random Forest | 308 | 40 | 0.0288 | 0.0761 | 0.0697 | -0.1434 |
| Financeiras | XGBoost | 308 | 40 | 0.0317 | 0.0788 | 0.0027 | -0.2154 |
| Financeiras | LightGBM | 308 | 40 | 0.0326 | 0.0770 | 0.0494 | -1.4379 |

## 7. Variável dependente da v9 (ΔLL/|LL|) — comparação

| Modelo | MAE | RMSE | R2_OOS | Skill_MAE | MAE_pool | RMSE_pool |
|---|---|---|---|---|---|---|
| Naïve | 1.8297 | 4.4633 | 0.0224 | 0.0000 | 1.8279 | 4.5305 |
| Média histórica | 2.5339 | 5.1955 | -0.3767 | -0.3952 | 2.5300 | 5.2530 |
| OLS | 2.2478 | 4.6565 | -0.0711 | -0.2332 | 2.2444 | 4.7166 |
| LightGBM | 2.2667 | 4.8319 | -0.1729 | -0.2462 | 2.2615 | 4.8942 |

## 8. OLS em painel (amostra completa; efeitos fixos de setor e ano; EP clusterizados por empresa)

| Alvo | Especificacao | Variavel | Coef | EP | p_valor | n | R2 |
|---|---|---|---|---|---|---|---|
| ΔLL/AT | (1) Persistência | ROA | -0.4631 | 0.0677 | 0.000 | 4702 | 0.237 |
| ΔLL/AT | (1) Persistência | Prejuizo | -0.0332 | 0.0092 | 0.000 | 4702 | 0.237 |
| ΔLL/AT | (1) Persistência | ROA:Prejuizo | 0.0360 | 0.1040 | 0.729 | 4702 | 0.237 |
| ΔLL/AT | (1) Persistência | dLL_AT | -0.0987 | 0.0302 | 0.001 | 4702 | 0.237 |
| ΔLL/AT | (1) Persistência | Tamanho | 0.0038 | 0.0014 | 0.007 | 4702 | 0.237 |
| ΔLL/AT | (1) Persistência | EndivTotal | -0.0799 | 0.0293 | 0.006 | 4702 | 0.237 |
| ΔLL/AT | (2) Caixa × accruals | CFO_AT | -0.2611 | 0.0614 | 0.000 | 4702 | 0.212 |
| ΔLL/AT | (2) Caixa × accruals | Accruals_AT | -0.3972 | 0.0657 | 0.000 | 4702 | 0.212 |
| ΔLL/AT | (2) Caixa × accruals | Prejuizo | -0.0151 | 0.0115 | 0.189 | 4702 | 0.212 |
| ΔLL/AT | (2) Caixa × accruals | dLL_AT | -0.1125 | 0.0307 | 0.000 | 4702 | 0.212 |
| ΔLL/AT | (2) Caixa × accruals | Tamanho | 0.0033 | 0.0014 | 0.017 | 4702 | 0.212 |
| ΔLL/AT | (2) Caixa × accruals | EndivTotal | -0.0742 | 0.0280 | 0.008 | 4702 | 0.212 |
| ΔEBITDA/AT | (1) Persistência | ROA | -0.2358 | 0.0537 | 0.000 | 4602 | 0.165 |
| ΔEBITDA/AT | (1) Persistência | Prejuizo | -0.0268 | 0.0068 | 0.000 | 4602 | 0.165 |
| ΔEBITDA/AT | (1) Persistência | ROA:Prejuizo | -0.1064 | 0.0680 | 0.118 | 4602 | 0.165 |
| ΔEBITDA/AT | (1) Persistência | dLL_AT | -0.0057 | 0.0288 | 0.843 | 4602 | 0.165 |
| ΔEBITDA/AT | (1) Persistência | Tamanho | 0.0007 | 0.0011 | 0.535 | 4602 | 0.165 |
| ΔEBITDA/AT | (1) Persistência | EndivTotal | -0.0285 | 0.0153 | 0.063 | 4602 | 0.165 |
| ΔEBITDA/AT | (2) Caixa × accruals | CFO_AT | -0.2643 | 0.0426 | 0.000 | 4602 | 0.152 |
| ΔEBITDA/AT | (2) Caixa × accruals | Accruals_AT | -0.3194 | 0.0438 | 0.000 | 4602 | 0.152 |
| ΔEBITDA/AT | (2) Caixa × accruals | Prejuizo | -0.0240 | 0.0072 | 0.001 | 4602 | 0.152 |
| ΔEBITDA/AT | (2) Caixa × accruals | dLL_AT | -0.0030 | 0.0312 | 0.924 | 4602 | 0.152 |
| ΔEBITDA/AT | (2) Caixa × accruals | Tamanho | -0.0002 | 0.0010 | 0.807 | 4602 | 0.152 |
| ΔEBITDA/AT | (2) Caixa × accruals | EndivTotal | -0.0266 | 0.0142 | 0.061 | 4602 | 0.152 |
| FCL/AT | (1) Persistência | ROA | 0.4389 | 0.0678 | 0.000 | 4679 | 0.111 |
| FCL/AT | (1) Persistência | Prejuizo | -0.0110 | 0.0070 | 0.116 | 4679 | 0.111 |
| FCL/AT | (1) Persistência | ROA:Prejuizo | -0.3569 | 0.0717 | 0.000 | 4679 | 0.111 |
| FCL/AT | (1) Persistência | dLL_AT | -0.0645 | 0.0199 | 0.001 | 4679 | 0.111 |
| FCL/AT | (1) Persistência | Tamanho | 0.0061 | 0.0022 | 0.005 | 4679 | 0.111 |
| FCL/AT | (1) Persistência | EndivTotal | 0.0168 | 0.0129 | 0.193 | 4679 | 0.111 |
| FCL/AT | (2) Caixa × accruals | CFO_AT | 0.4656 | 0.0516 | 0.000 | 4679 | 0.164 |
| FCL/AT | (2) Caixa × accruals | Accruals_AT | 0.0491 | 0.0261 | 0.060 | 4679 | 0.164 |
| FCL/AT | (2) Caixa × accruals | Prejuizo | -0.0139 | 0.0063 | 0.027 | 4679 | 0.164 |
| FCL/AT | (2) Caixa × accruals | dLL_AT | -0.0166 | 0.0194 | 0.392 | 4679 | 0.164 |
| FCL/AT | (2) Caixa × accruals | Tamanho | 0.0034 | 0.0018 | 0.060 | 4679 | 0.164 |
| FCL/AT | (2) Caixa × accruals | EndivTotal | 0.0092 | 0.0098 | 0.348 | 4679 | 0.164 |

## 9. QP2 — SHAP (previsões fora da amostra, modelo de gradient boosting com menor MAE)

### ΔLL/AT

| Variável | mean_abs_shap |
|---|---|
| ROA | 0.0229 |
| EBITDA_AT | 0.0093 |
| dLL_AT | 0.0085 |
| EndivTotal | 0.0076 |
| ROE | 0.0065 |
| Accruals_AT | 0.0058 |
| dEBITDA_AT | 0.0051 |
| LiqImediata | 0.0043 |
| MargemLiq | 0.0042 |
| CFO_AT | 0.0038 |

![SHAP ΔLL/AT](figuras/shap_Y_LL.png)

### ΔEBITDA/AT

| Variável | mean_abs_shap |
|---|---|
| EBITDA_AT | 0.0159 |
| dEBITDA_AT | 0.0051 |
| ROA | 0.0036 |
| VarRec | 0.0027 |
| Accruals_AT | 0.0026 |
| FCL_AT | 0.0019 |
| LiqImediata | 0.0019 |
| dLL_AT | 0.0018 |
| LB_AT | 0.0017 |
| CFO_AT | 0.0017 |

![SHAP ΔEBITDA/AT](figuras/shap_Y_EBITDA.png)

### FCL/AT

| Variável | mean_abs_shap |
|---|---|
| FCL_AT | 0.0208 |
| Capex_AT | 0.0097 |
| EBITDA_AT | 0.0084 |
| Tamanho | 0.0070 |
| ROA | 0.0069 |
| CaixaAtivo | 0.0064 |
| VarRec | 0.0051 |
| Giro | 0.0041 |
| dEBITDA_AT | 0.0041 |
| CFO_AT | 0.0038 |

![SHAP FCL/AT](figuras/shap_Y_FCL.png)

- Estabilidade do ranking entre rodadas (Spearman médio): `ΔLL/AT XGBoost estab 0.728 {'ROA': 0.02290000021457672, 'EBITDA_AT': 0.00930000003427267, 'dLL_AT': 0.008500000461935997, 'EndivTotal': 0.007600000128149986, 'ROE': 0.006500000134110451, 'Accruals_AT': 0.005799999926239252}`
- Estabilidade do ranking entre rodadas (Spearman médio): `ΔEBITDA/AT LightGBM estab 0.685 {'EBITDA_AT': 0.0159, 'dEBITDA_AT': 0.0051, 'ROA': 0.0036, 'VarRec': 0.0027, 'Accruals_AT': 0.0026, 'FCL_AT': 0.0019}`
- Estabilidade do ranking entre rodadas (Spearman médio): `FCL/AT LightGBM estab 0.74 {'FCL_AT': 0.0208, 'Capex_AT': 0.0097, 'EBITDA_AT': 0.0084, 'Tamanho': 0.007, 'ROA': 0.0069, 'CaixaAtivo': 0.0064}`

Correlação de Spearman entre os rankings SHAP das três variáveis dependentes:

| index | ΔLL/AT | ΔEBITDA/AT | FCL/AT |
|---|---|---|---|
| ΔLL/AT | 1.0000 | 0.5922 | 0.1766 |
| ΔEBITDA/AT | 0.5922 | 1.0000 | 0.4961 |
| FCL/AT | 0.1766 | 0.4961 | 1.0000 |

## 10. QP3 — DoWhy exploratório

![DAGs](figuras/dags_dowhy.png)

| Analise | Tratamento | Resultado | n | Efeito | IC95_inf | IC95_sup | escala_tratamento | placebo_novo_efeito | placebo_p | causa_comum_aleatoria_novo_efeito | causa_comum_aleatoria_p | subamostra_80_novo_efeito | subamostra_80_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Investimento → ΔEBITDA | Capex_AT | ΔEBITDA/AT | 4402 | 0.0056 | 0.0022 | 0.0091 | 1 desvio-padrão | 0.0002 | 0.4625 | 0.0056 | 0.4874 | 0.0056 | 0.4980 |
| Endividamento → ΔLL | EndivTotal | ΔLL/AT | 4703 | -0.0297 | -0.0341 | -0.0252 | 1 desvio-padrão | -0.0002 | 0.4619 | -0.0297 | 0.4924 | -0.0291 | 0.4343 |
| Governança (NM/N2) → ΔLL | GovAlta | ΔLL/AT | 4930 | 0.0119 | 0.0031 | 0.0208 | binário (NM/N2 = 1) | -0.0001 | 0.4947 | 0.0119 | 0.4487 | 0.0117 | 0.4632 |
