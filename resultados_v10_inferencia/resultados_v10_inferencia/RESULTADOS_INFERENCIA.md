# Inferência robusta à dependência entre empresas no mesmo ano — testes de diferença de perdas (v10)

Data: 08/11/2026 14:29. Fonte: `resultados_v10/tabelas/previsoes_<alvo>.csv` (nenhum modelo retreinado). Diferença de perdas por observação: d = L(modelo) − L(referência); negativo = modelo melhor. Avaliação contra o y da v10 (winsorizado com os limites do treino).

**Trava 1 (replicação da Tabela 4):** APROVADA — 36 comparações (RF, XGBoost, LightGBM × Naïve/OLS × 2 perdas × 3 alvos); diferença máxima da média 2.2e-11 (tolerância 1e-6); p-valores idênticos em 3 casas decimais.

**Métodos:** (a) EP clusterizado por empresa, normal (v10); (b) EP clusterizado por ano (9 grupos), t com 8 g.l.; (c) EP em dois sentidos empresa × ano (Cameron–Gelbach–Miller), t com 8 g.l.; (d) teste t sobre as 9 médias anuais de d (8 g.l.); (e) bootstrap por blocos de ano (5.000 réplicas, semente 42, média empilhada recentrada, bilateral).

## (i) P-valores pelos cinco métodos

| Alvo | Referência | Modelo | Perda | Dif. média | (a) empresa | (b) ano | (c) dois sentidos | (d) médias anuais | (e) bootstrap ano |
|---|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Naïve | OLS | absoluta | +0,01987 | <0,001 | 0,022 | 0,021 | 0,023 | 0,003 |
| ΔLL/AT | Naïve | OLS | quadratica | +0,00006 | 0,990 | 0,990 | 0,984 | 0,992 | 0,990 |
| ΔLL/AT | Naïve | Random Forest | absoluta | -0,00550 | <0,001 | 0,009 | 0,005 | 0,008 | <0,001 |
| ΔLL/AT | Naïve | Random Forest | quadratica | -0,00782 | 0,022 | 0,099 | 0,043 | 0,090 | 0,046 |
| ΔLL/AT | Naïve | XGBoost | absoluta | -0,00108 | 0,478 | 0,653 | 0,621 | 0,686 | 0,625 |
| ΔLL/AT | Naïve | XGBoost | quadratica | +0,00236 | 0,534 | 0,581 | 0,445 | 0,585 | 0,576 |
| ΔLL/AT | Naïve | LightGBM | absoluta | +0,00155 | 0,271 | 0,551 | 0,523 | 0,527 | 0,525 |
| ΔLL/AT | Naïve | LightGBM | quadratica | +0,00206 | 0,574 | 0,690 | 0,634 | 0,697 | 0,667 |
| ΔLL/AT | OLS | Random Forest | absoluta | -0,02537 | <0,001 | 0,007 | 0,007 | 0,007 | <0,001 |
| ΔLL/AT | OLS | Random Forest | quadratica | -0,00787 | <0,001 | 0,034 | 0,006 | 0,033 | 0,005 |
| ΔLL/AT | OLS | XGBoost | absoluta | -0,02095 | <0,001 | 0,010 | 0,011 | 0,010 | 0,001 |
| ΔLL/AT | OLS | XGBoost | quadratica | +0,00231 | 0,737 | 0,721 | 0,709 | 0,714 | 0,700 |
| ΔLL/AT | OLS | LightGBM | absoluta | -0,01833 | <0,001 | 0,010 | 0,011 | 0,010 | <0,001 |
| ΔLL/AT | OLS | LightGBM | quadratica | +0,00200 | 0,767 | 0,622 | 0,701 | 0,628 | 0,591 |
| ΔEBITDA/AT | Naïve | OLS | absoluta | +0,00416 | 0,001 | 0,177 | 0,186 | 0,160 | 0,109 |
| ΔEBITDA/AT | Naïve | OLS | quadratica | +0,00118 | 0,467 | 0,498 | 0,492 | 0,473 | 0,464 |
| ΔEBITDA/AT | Naïve | Random Forest | absoluta | -0,00542 | <0,001 | <0,001 | <0,001 | <0,001 | <0,001 |
| ΔEBITDA/AT | Naïve | Random Forest | quadratica | -0,00278 | <0,001 | 0,004 | 0,004 | 0,004 | <0,001 |
| ΔEBITDA/AT | Naïve | XGBoost | absoluta | -0,00343 | <0,001 | 0,011 | 0,010 | 0,013 | <0,001 |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | -0,00160 | 0,007 | 0,081 | 0,082 | 0,093 | 0,031 |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | -0,00344 | 0,004 | 0,091 | 0,092 | 0,114 | 0,042 |
| ΔEBITDA/AT | Naïve | LightGBM | quadratica | +0,00020 | 0,922 | 0,942 | 0,942 | 0,902 | 0,926 |
| ΔEBITDA/AT | OLS | Random Forest | absoluta | -0,00957 | <0,001 | 0,006 | 0,007 | 0,006 | <0,001 |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | -0,00396 | 0,036 | 0,074 | 0,077 | 0,075 | 0,028 |
| ΔEBITDA/AT | OLS | XGBoost | absoluta | -0,00759 | <0,001 | 0,008 | 0,010 | 0,007 | <0,001 |
| ΔEBITDA/AT | OLS | XGBoost | quadratica | -0,00278 | 0,140 | 0,225 | 0,225 | 0,230 | 0,128 |
| ΔEBITDA/AT | OLS | LightGBM | absoluta | -0,00760 | <0,001 | 0,002 | 0,003 | 0,002 | <0,001 |
| ΔEBITDA/AT | OLS | LightGBM | quadratica | -0,00098 | 0,724 | 0,775 | 0,775 | 0,795 | 0,735 |
| FCL/AT | Naïve | OLS | absoluta | -0,00791 | <0,001 | 0,001 | 0,002 | 0,001 | <0,001 |
| FCL/AT | Naïve | OLS | quadratica | -0,00543 | <0,001 | 0,003 | 0,003 | 0,003 | <0,001 |
| FCL/AT | Naïve | Random Forest | absoluta | -0,01178 | <0,001 | <0,001 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | Random Forest | quadratica | -0,00598 | <0,001 | 0,003 | 0,003 | 0,003 | <0,001 |
| FCL/AT | Naïve | XGBoost | absoluta | -0,01034 | <0,001 | 0,001 | 0,001 | 0,001 | <0,001 |
| FCL/AT | Naïve | XGBoost | quadratica | -0,00574 | <0,001 | 0,004 | 0,004 | 0,004 | <0,001 |
| FCL/AT | Naïve | LightGBM | absoluta | -0,01036 | <0,001 | <0,001 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | LightGBM | quadratica | -0,00569 | <0,001 | 0,003 | 0,004 | 0,004 | <0,001 |
| FCL/AT | OLS | Random Forest | absoluta | -0,00387 | <0,001 | 0,063 | 0,067 | 0,059 | 0,019 |
| FCL/AT | OLS | Random Forest | quadratica | -0,00054 | 0,006 | 0,210 | 0,218 | 0,188 | 0,156 |
| FCL/AT | OLS | XGBoost | absoluta | -0,00243 | <0,001 | 0,292 | 0,298 | 0,258 | 0,231 |
| FCL/AT | OLS | XGBoost | quadratica | -0,00031 | 0,183 | 0,582 | 0,586 | 0,520 | 0,554 |
| FCL/AT | OLS | LightGBM | absoluta | -0,00244 | 0,002 | 0,185 | 0,197 | 0,167 | 0,117 |
| FCL/AT | OLS | LightGBM | quadratica | -0,00026 | 0,267 | 0,544 | 0,555 | 0,488 | 0,509 |

## (ii) Comparações cuja conclusão a 5% muda entre o método (a) e os demais

Total de comparações: 42. Mudanças em relação a (a): (b) 9; (c) 8; (d) 9; (e) 4.

| Alvo | Referência | Modelo | Perda | Método | p (a) | p (método) | Signif. (a) | Signif. (método) |
|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Naïve | Random Forest | quadratica | b | 0,022 | 0,099 | sim | não |
| ΔLL/AT | Naïve | Random Forest | quadratica | d | 0,022 | 0,090 | sim | não |
| ΔEBITDA/AT | Naïve | OLS | absoluta | b | 0,001 | 0,177 | sim | não |
| ΔEBITDA/AT | Naïve | OLS | absoluta | c | 0,001 | 0,186 | sim | não |
| ΔEBITDA/AT | Naïve | OLS | absoluta | d | 0,001 | 0,160 | sim | não |
| ΔEBITDA/AT | Naïve | OLS | absoluta | e | 0,001 | 0,109 | sim | não |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | b | 0,007 | 0,081 | sim | não |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | c | 0,007 | 0,082 | sim | não |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | d | 0,007 | 0,093 | sim | não |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | b | 0,004 | 0,091 | sim | não |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | c | 0,004 | 0,092 | sim | não |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | d | 0,004 | 0,114 | sim | não |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | b | 0,036 | 0,074 | sim | não |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | c | 0,036 | 0,077 | sim | não |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | d | 0,036 | 0,075 | sim | não |
| FCL/AT | OLS | Random Forest | absoluta | b | <0,001 | 0,063 | sim | não |
| FCL/AT | OLS | Random Forest | absoluta | c | <0,001 | 0,067 | sim | não |
| FCL/AT | OLS | Random Forest | absoluta | d | <0,001 | 0,059 | sim | não |
| FCL/AT | OLS | Random Forest | quadratica | b | 0,006 | 0,210 | sim | não |
| FCL/AT | OLS | Random Forest | quadratica | c | 0,006 | 0,218 | sim | não |
| FCL/AT | OLS | Random Forest | quadratica | d | 0,006 | 0,188 | sim | não |
| FCL/AT | OLS | Random Forest | quadratica | e | 0,006 | 0,156 | sim | não |
| FCL/AT | OLS | XGBoost | absoluta | b | <0,001 | 0,292 | sim | não |
| FCL/AT | OLS | XGBoost | absoluta | c | <0,001 | 0,298 | sim | não |
| FCL/AT | OLS | XGBoost | absoluta | d | <0,001 | 0,258 | sim | não |
| FCL/AT | OLS | XGBoost | absoluta | e | <0,001 | 0,231 | sim | não |
| FCL/AT | OLS | LightGBM | absoluta | b | 0,002 | 0,185 | sim | não |
| FCL/AT | OLS | LightGBM | absoluta | c | 0,002 | 0,197 | sim | não |
| FCL/AT | OLS | LightGBM | absoluta | d | 0,002 | 0,167 | sim | não |
| FCL/AT | OLS | LightGBM | absoluta | e | 0,002 | 0,117 | sim | não |

## (iii) P-valores ajustados para multiplicidade (36 testes: RF, XGBoost, LightGBM × Naïve/OLS × 2 perdas × 3 alvos)

| Alvo | Referência | Modelo | Perda | (d) bruto | (d) Holm | (d) BH | (e) bruto | (e) Holm | (e) BH |
|---|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Naïve | Random Forest | absoluta | 0,008 | 0,199 | 0,023 | <0,001 | <0,001 | <0,001 |
| ΔLL/AT | Naïve | Random Forest | quadratica | 0,090 | 1,000 | 0,160 | 0,046 | 0,693 | 0,076 |
| ΔLL/AT | Naïve | XGBoost | absoluta | 0,686 | 1,000 | 0,757 | 0,625 | 1,000 | 0,703 |
| ΔLL/AT | Naïve | XGBoost | quadratica | 0,585 | 1,000 | 0,702 | 0,576 | 1,000 | 0,687 |
| ΔLL/AT | Naïve | LightGBM | absoluta | 0,527 | 1,000 | 0,655 | 0,525 | 1,000 | 0,674 |
| ΔLL/AT | Naïve | LightGBM | quadratica | 0,697 | 1,000 | 0,757 | 0,667 | 1,000 | 0,727 |
| ΔLL/AT | OLS | Random Forest | absoluta | 0,007 | 0,186 | 0,022 | <0,001 | 0,005 | <0,001 |
| ΔLL/AT | OLS | Random Forest | quadratica | 0,033 | 0,660 | 0,070 | 0,005 | 0,108 | 0,011 |
| ΔLL/AT | OLS | XGBoost | absoluta | 0,010 | 0,238 | 0,025 | 0,001 | 0,025 | 0,003 |
| ΔLL/AT | OLS | XGBoost | quadratica | 0,714 | 1,000 | 0,757 | 0,700 | 1,000 | 0,741 |
| ΔLL/AT | OLS | LightGBM | absoluta | 0,010 | 0,238 | 0,025 | <0,001 | 0,013 | 0,001 |
| ΔLL/AT | OLS | LightGBM | quadratica | 0,628 | 1,000 | 0,729 | 0,591 | 1,000 | 0,687 |
| ΔEBITDA/AT | Naïve | Random Forest | absoluta | <0,001 | 0,011 | 0,007 | <0,001 | <0,001 | <0,001 |
| ΔEBITDA/AT | Naïve | Random Forest | quadratica | 0,004 | 0,114 | 0,016 | <0,001 | <0,001 | <0,001 |
| ΔEBITDA/AT | Naïve | XGBoost | absoluta | 0,013 | 0,279 | 0,030 | <0,001 | 0,010 | 0,001 |
| ΔEBITDA/AT | Naïve | XGBoost | quadratica | 0,093 | 1,000 | 0,160 | 0,031 | 0,530 | 0,056 |
| ΔEBITDA/AT | Naïve | LightGBM | absoluta | 0,114 | 1,000 | 0,186 | 0,042 | 0,678 | 0,073 |
| ΔEBITDA/AT | Naïve | LightGBM | quadratica | 0,902 | 1,000 | 0,902 | 0,926 | 1,000 | 0,926 |
| ΔEBITDA/AT | OLS | Random Forest | absoluta | 0,006 | 0,157 | 0,021 | <0,001 | 0,010 | 0,001 |
| ΔEBITDA/AT | OLS | Random Forest | quadratica | 0,075 | 1,000 | 0,142 | 0,028 | 0,500 | 0,053 |
| ΔEBITDA/AT | OLS | XGBoost | absoluta | 0,007 | 0,186 | 0,022 | <0,001 | <0,001 | <0,001 |
| ΔEBITDA/AT | OLS | XGBoost | quadratica | 0,230 | 1,000 | 0,331 | 0,128 | 1,000 | 0,192 |
| ΔEBITDA/AT | OLS | LightGBM | absoluta | 0,002 | 0,055 | 0,012 | <0,001 | <0,001 | <0,001 |
| ΔEBITDA/AT | OLS | LightGBM | quadratica | 0,795 | 1,000 | 0,818 | 0,735 | 1,000 | 0,756 |
| FCL/AT | Naïve | Random Forest | absoluta | <0,001 | 0,014 | 0,007 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | Random Forest | quadratica | 0,003 | 0,098 | 0,016 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | XGBoost | absoluta | 0,001 | 0,037 | 0,010 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | XGBoost | quadratica | 0,004 | 0,114 | 0,016 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | LightGBM | absoluta | <0,001 | 0,023 | 0,008 | <0,001 | <0,001 | <0,001 |
| FCL/AT | Naïve | LightGBM | quadratica | 0,004 | 0,114 | 0,016 | <0,001 | 0,005 | <0,001 |
| FCL/AT | OLS | Random Forest | absoluta | 0,059 | 1,000 | 0,118 | 0,019 | 0,369 | 0,039 |
| FCL/AT | OLS | Random Forest | quadratica | 0,188 | 1,000 | 0,282 | 0,156 | 1,000 | 0,225 |
| FCL/AT | OLS | XGBoost | absoluta | 0,258 | 1,000 | 0,357 | 0,231 | 1,000 | 0,320 |
| FCL/AT | OLS | XGBoost | quadratica | 0,520 | 1,000 | 0,655 | 0,554 | 1,000 | 0,687 |
| FCL/AT | OLS | LightGBM | absoluta | 0,167 | 1,000 | 0,261 | 0,117 | 1,000 | 0,183 |
| FCL/AT | OLS | LightGBM | quadratica | 0,488 | 1,000 | 0,651 | 0,509 | 1,000 | 0,674 |

Número de testes com p ajustado < 0,05: (d) Holm 4, (d) BH 16; (e) Holm 16, (e) BH 18.

## (iv) MAE por ano previsto e contagem de sinais

"Anos < Naïve" = número dos 9 anos em que o MAE do modelo é menor que o do Naïve; "Anos RF < modelo" = número dos 9 anos em que o MAE do RF é menor que o do modelo da linha.

| Alvo | Modelo | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Anos < Naïve | Anos RF < modelo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ΔLL/AT | Naïve | 0,0883 | 0,0695 | 0,0695 | 0,0778 | 0,0954 | 0,0722 | 0,0650 | 0,0760 | 0,0728 | – | 8 |
| ΔLL/AT | Média histórica | 0,1284 | 0,0855 | 0,0810 | 0,0856 | 0,1009 | 0,0865 | 0,0815 | 0,0794 | 0,0782 | 0 | 9 |
| ΔLL/AT | OLS | 0,1415 | 0,1271 | 0,1001 | 0,0878 | 0,0971 | 0,0851 | 0,0767 | 0,0822 | 0,0725 | 1 | 9 |
| ΔLL/AT | Random Forest | 0,0797 | 0,0643 | 0,0671 | 0,0764 | 0,0874 | 0,0750 | 0,0572 | 0,0700 | 0,0590 | 8 | – |
| ΔLL/AT | XGBoost | 0,1040 | 0,0657 | 0,0660 | 0,0764 | 0,0971 | 0,0750 | 0,0584 | 0,0699 | 0,0647 | 6 | 7 |
| ΔLL/AT | LightGBM | 0,1017 | 0,0776 | 0,0725 | 0,0820 | 0,0925 | 0,0806 | 0,0573 | 0,0689 | 0,0683 | 4 | 8 |
| ΔEBITDA/AT | Naïve | 0,0725 | 0,0577 | 0,0641 | 0,0716 | 0,0889 | 0,0655 | 0,0574 | 0,0550 | 0,0572 | – | 9 |
| ΔEBITDA/AT | Média histórica | 0,0845 | 0,0701 | 0,0682 | 0,0761 | 0,0953 | 0,0727 | 0,0676 | 0,0615 | 0,0622 | 0 | 9 |
| ΔEBITDA/AT | OLS | 0,0828 | 0,0775 | 0,0780 | 0,0787 | 0,0864 | 0,0650 | 0,0541 | 0,0537 | 0,0536 | 5 | 9 |
| ΔEBITDA/AT | Random Forest | 0,0680 | 0,0514 | 0,0617 | 0,0689 | 0,0779 | 0,0623 | 0,0517 | 0,0495 | 0,0498 | 9 | – |
| ΔEBITDA/AT | XGBoost | 0,0681 | 0,0604 | 0,0623 | 0,0700 | 0,0800 | 0,0629 | 0,0536 | 0,0494 | 0,0526 | 8 | 8 |
| ΔEBITDA/AT | LightGBM | 0,0697 | 0,0670 | 0,0621 | 0,0689 | 0,0777 | 0,0623 | 0,0523 | 0,0507 | 0,0493 | 8 | 7 |
| FCL/AT | Naïve | 0,0873 | 0,0723 | 0,0758 | 0,0771 | 0,1018 | 0,0910 | 0,0813 | 0,0665 | 0,0674 | – | 9 |
| FCL/AT | Média histórica | 0,0757 | 0,0718 | 0,0699 | 0,0830 | 0,0979 | 0,0899 | 0,0771 | 0,0731 | 0,0726 | 6 | 9 |
| FCL/AT | OLS | 0,0780 | 0,0703 | 0,0637 | 0,0729 | 0,0974 | 0,0786 | 0,0650 | 0,0613 | 0,0628 | 9 | 7 |
| FCL/AT | Random Forest | 0,0633 | 0,0596 | 0,0614 | 0,0734 | 0,0938 | 0,0806 | 0,0643 | 0,0606 | 0,0561 | 9 | – |
| FCL/AT | XGBoost | 0,0638 | 0,0602 | 0,0627 | 0,0729 | 0,0963 | 0,0870 | 0,0660 | 0,0598 | 0,0571 | 9 | 7 |
| FCL/AT | LightGBM | 0,0649 | 0,0639 | 0,0622 | 0,0742 | 0,0941 | 0,0832 | 0,0657 | 0,0607 | 0,0573 | 9 | 9 |

## Testes com y bruto (RF vs. Naïve, métodos b e d)

Status: pasta existe, mas não contém y bruto por observação (apenas tabelas agregadas: diagnostico_winsorizacao.csv, metricas_y_bruto.csv, testes_perdas_y_bruto.csv, trava1_winsorizacao.csv, trava2_mae_v10.csv); passo não executado.

Tempo de execução: 0.8 s.
