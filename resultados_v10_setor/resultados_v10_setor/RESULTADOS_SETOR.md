# Análise adicional — controle por setor (v10)

- **Data:** 08/11/2026 09:30
- **Fonte das previsões:** arquivos reaproveitados `resultados_v10/tabelas/previsoes_Y_LL.csv`, `previsoes_Y_EBITDA.csv` e `previsoes_Y_FCL.csv` (previsões fora da amostra das 9 rodadas, anos previstos 2017–2025, cenário principal de winsorização 1%/99%). **Nenhum modelo foi retreinado.**
- **Trava de integridade (Passo 1d):** APROVADA — MAE pooled recalculado para 18 combinações modelo × alvo; diferença absoluta máxima em relação a `metricas_<alvo>.csv` = 7.17e-12 (tolerância 0,0005). Ex.: ΔLL/AT, Naïve 0,0763 e Random Forest 0,0708.
- **Média histórica setorial (Passo 3):** a variável dependente do treino não consta das previsões; o painel foi reconstruído do Excel com a mesma lógica do `pipeline_v10.py` (somente dados). Validação: a reconstrução reproduz exatamente as colunas `y` e `MediaHist` das previsões (diferença máxima 8.9e-16; 0 previsões sem correspondência).
- **Setor:** variável "Setor Economatica" (a mesma da v10). Observação: "Outros" é um setor da própria classificação Economatica; "Outros setores" é o agrupamento dos setores com menos de 60 previsões.
- **Tempo de execução do script:** 8.5 s

## Setores agrupados em "Outros setores" (menos de 60 previsões no alvo)

| Alvo | Setor agrupado | n previsões |
|---|---|---|
| ΔLL/AT | Eletroeletrônicos | 50 |
| ΔLL/AT | Minerais não Met | 21 |
| ΔLL/AT | Mineração | 53 |
| ΔLL/AT | Máquinas Indust | 56 |
| ΔLL/AT | Papel e Celulose | 38 |
| ΔLL/AT | Telecomunicações | 58 |
| ΔEBITDA/AT | Agro e Pesca | 57 |
| ΔEBITDA/AT | Eletroeletrônicos | 43 |
| ΔEBITDA/AT | Minerais não Met | 21 |
| ΔEBITDA/AT | Mineração | 48 |
| ΔEBITDA/AT | Máquinas Indust | 47 |
| ΔEBITDA/AT | Papel e Celulose | 38 |
| ΔEBITDA/AT | Telecomunicações | 55 |
| FCL/AT | Eletroeletrônicos | 47 |
| FCL/AT | Minerais não Met | 21 |
| FCL/AT | Mineração | 51 |
| FCL/AT | Máquinas Indust | 52 |
| FCL/AT | Papel e Celulose | 38 |
| FCL/AT | Telecomunicações | 58 |

## ΔLL/AT — MAE e ganho sobre o Naïve por setor (Passo 2)

Ganho = 1 − MAE_modelo / MAE_Naïve.

| Setor | n prev. | n emp. | Naïve | Média hist. | OLS | RF | XGB | LGBM | Ganho Média hist. | Ganho OLS | Ganho RF | Ganho XGB | Ganho LGBM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Outros | 784 | 110 | 0,0703 | 0,0788 | 0,0936 | 0,0642 | 0,0691 | 0,0742 | -12,0% | -33,1% | 8,8% | 1,8% | -5,4% |
| Energia Elétrica | 475 | 61 | 0,0342 | 0,0394 | 0,0546 | 0,0339 | 0,0370 | 0,0383 | -15,3% | -60,0% | 0,7% | -8,3% | -12,1% |
| Comércio | 300 | 45 | 0,0615 | 0,0748 | 0,0782 | 0,0582 | 0,0562 | 0,0609 | -21,6% | -27,1% | 5,4% | 8,7% | 1,1% |
| Construção | 288 | 36 | 0,0841 | 0,0940 | 0,1083 | 0,0784 | 0,0826 | 0,0905 | -11,7% | -28,8% | 6,8% | 1,8% | -7,6% |
| Transporte Serviç | 197 | 24 | 0,0620 | 0,0664 | 0,0912 | 0,0556 | 0,0553 | 0,0563 | -7,1% | -47,1% | 10,4% | 10,9% | 9,3% |
| Textil | 176 | 21 | 0,0933 | 0,0979 | 0,0993 | 0,0915 | 0,0862 | 0,0933 | -4,9% | -6,4% | 1,9% | 7,6% | 0,0% |
| Siderur & Metalur | 165 | 20 | 0,0982 | 0,1098 | 0,1092 | 0,0882 | 0,0944 | 0,0967 | -11,8% | -11,1% | 10,2% | 3,9% | 1,5% |
| Veiculos e peças | 135 | 15 | 0,1795 | 0,1748 | 0,1800 | 0,1610 | 0,1759 | 0,1849 | 2,6% | -0,3% | 10,3% | 2,0% | -3,0% |
| Petróleo e Gas | 102 | 14 | 0,1415 | 0,2759 | 0,1631 | 0,1202 | 0,1684 | 0,1332 | -94,9% | -15,2% | 15,1% | -19,0% | 5,9% |
| Alimentos e Beb | 99 | 13 | 0,0511 | 0,0554 | 0,0734 | 0,0483 | 0,0487 | 0,0522 | -8,4% | -43,8% | 5,4% | 4,7% | -2,2% |
| Software e Dados | 91 | 13 | 0,0583 | 0,0916 | 0,0960 | 0,0585 | 0,0679 | 0,0608 | -57,1% | -64,8% | -0,4% | -16,5% | -4,3% |
| Química | 84 | 11 | 0,1252 | 0,1368 | 0,1418 | 0,1125 | 0,1100 | 0,1152 | -9,2% | -13,2% | 10,2% | 12,2% | 8,0% |
| Agro e Pesca | 69 | 11 | 0,0620 | 0,0746 | 0,0795 | 0,0632 | 0,0650 | 0,0624 | -20,4% | -28,2% | -2,0% | -4,9% | -0,7% |
| Outros setores | 276 | 42 | 0,0884 | 0,1058 | 0,1077 | 0,0845 | 0,0869 | 0,0899 | -19,7% | -21,9% | 4,4% | 1,7% | -1,7% |

### ΔLL/AT — teste de diferença de perdas (perda absoluta) contra o Naïve, por setor

Diferença média = MAE do modelo − MAE do Naïve, por observação (negativo = modelo melhor); EP clusterizados por empresa; p-valor entre parênteses.

| Setor | Média hist. | OLS | RF | XGB | LGBM |
|---|---|---|---|---|---|
| Outros | +0,0084 (<0,001) | +0,0233 (<0,001) | -0,0062 (0,002) | -0,0013 (0,589) | +0,0038 (0,138) |
| Energia Elétrica | +0,0052 (<0,001) | +0,0205 (<0,001) | -0,0002 (0,831) | +0,0028 (0,056) | +0,0041 (0,007) |
| Comércio | +0,0133 (0,005) | +0,0166 (0,004) | -0,0033 (0,337) | -0,0054 (0,197) | -0,0007 (0,830) |
| Construção | +0,0098 (<0,001) | +0,0242 (<0,001) | -0,0057 (0,048) | -0,0015 (0,730) | +0,0064 (0,153) |
| Transporte Serviç | +0,0044 (<0,001) | +0,0292 (<0,001) | -0,0065 (0,034) | -0,0068 (0,014) | -0,0058 (0,090) |
| Textil | +0,0046 (0,048) | +0,0060 (0,348) | -0,0018 (0,716) | -0,0071 (0,106) | -0,0000 (0,995) |
| Siderur & Metalur | +0,0116 (0,006) | +0,0109 (0,058) | -0,0100 (0,041) | -0,0039 (0,396) | -0,0015 (0,759) |
| Veiculos e peças | -0,0047 (0,726) | +0,0005 (0,973) | -0,0185 (0,132) | -0,0036 (0,445) | +0,0054 (0,756) |
| Petróleo e Gas | +0,1344 (0,151) | +0,0216 (0,645) | -0,0214 (0,464) | +0,0268 (0,456) | -0,0084 (0,662) |
| Alimentos e Beb | +0,0043 (<0,001) | +0,0224 (<0,001) | -0,0028 (0,227) | -0,0024 (0,275) | +0,0011 (0,534) |
| Software e Dados | +0,0333 (0,136) | +0,0377 (<0,001) | +0,0002 (0,916) | +0,0096 (0,170) | +0,0025 (0,539) |
| Química | +0,0116 (<0,001) | +0,0165 (0,013) | -0,0127 (0,084) | -0,0152 (0,085) | -0,0100 (0,380) |
| Agro e Pesca | +0,0126 (0,288) | +0,0175 (<0,001) | +0,0012 (0,053) | +0,0030 (0,039) | +0,0004 (0,905) |
| Outros setores | +0,0174 (0,028) | +0,0193 (0,002) | -0,0039 (0,268) | -0,0015 (0,748) | +0,0015 (0,760) |

## ΔEBITDA/AT — MAE e ganho sobre o Naïve por setor (Passo 2)

Ganho = 1 − MAE_modelo / MAE_Naïve.

| Setor | n prev. | n emp. | Naïve | Média hist. | OLS | RF | XGB | LGBM | Ganho Média hist. | Ganho OLS | Ganho RF | Ganho XGB | Ganho LGBM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Outros | 742 | 104 | 0,0688 | 0,0749 | 0,0736 | 0,0636 | 0,0644 | 0,0643 | -8,9% | -7,0% | 7,5% | 6,4% | 6,4% |
| Energia Elétrica | 458 | 59 | 0,0367 | 0,0392 | 0,0391 | 0,0340 | 0,0345 | 0,0338 | -6,9% | -6,6% | 7,3% | 6,0% | 7,9% |
| Construção | 284 | 36 | 0,0684 | 0,0743 | 0,0721 | 0,0640 | 0,0650 | 0,0645 | -8,6% | -5,4% | 6,4% | 5,0% | 5,7% |
| Comércio | 280 | 44 | 0,0644 | 0,0698 | 0,0634 | 0,0544 | 0,0608 | 0,0694 | -8,3% | 1,5% | 15,5% | 5,6% | -7,8% |
| Transporte Serviç | 186 | 23 | 0,0636 | 0,0663 | 0,0639 | 0,0559 | 0,0587 | 0,0561 | -4,1% | -0,5% | 12,1% | 7,8% | 11,9% |
| Textil | 167 | 20 | 0,0598 | 0,0648 | 0,0662 | 0,0557 | 0,0563 | 0,0570 | -8,4% | -10,7% | 6,8% | 5,9% | 4,7% |
| Siderur & Metalur | 155 | 18 | 0,0814 | 0,0897 | 0,0850 | 0,0803 | 0,0826 | 0,0801 | -10,1% | -4,4% | 1,4% | -1,5% | 1,6% |
| Veiculos e peças | 126 | 14 | 0,0746 | 0,0812 | 0,0712 | 0,0620 | 0,0668 | 0,0622 | -8,8% | 4,6% | 16,9% | 10,5% | 16,6% |
| Petróleo e Gas | 99 | 14 | 0,1195 | 0,1628 | 0,1621 | 0,1022 | 0,1136 | 0,1018 | -36,2% | -35,6% | 14,5% | 5,0% | 14,8% |
| Alimentos e Beb | 87 | 12 | 0,0364 | 0,0387 | 0,0390 | 0,0343 | 0,0338 | 0,0348 | -6,3% | -7,3% | 5,7% | 7,0% | 4,2% |
| Química | 82 | 10 | 0,0919 | 0,1037 | 0,0925 | 0,0874 | 0,0892 | 0,0875 | -12,9% | -0,7% | 4,8% | 2,8% | 4,7% |
| Software e Dados | 78 | 12 | 0,0752 | 0,1010 | 0,0943 | 0,0775 | 0,0709 | 0,0790 | -34,3% | -25,5% | -3,2% | 5,7% | -5,1% |
| Outros setores | 309 | 51 | 0,0730 | 0,0837 | 0,0729 | 0,0682 | 0,0712 | 0,0711 | -14,6% | 0,1% | 6,6% | 2,5% | 2,6% |

### ΔEBITDA/AT — teste de diferença de perdas (perda absoluta) contra o Naïve, por setor

Diferença média = MAE do modelo − MAE do Naïve, por observação (negativo = modelo melhor); EP clusterizados por empresa; p-valor entre parênteses.

| Setor | Média hist. | OLS | RF | XGB | LGBM |
|---|---|---|---|---|---|
| Outros | +0,0061 (<0,001) | +0,0048 (0,042) | -0,0052 (<0,001) | -0,0044 (<0,001) | -0,0044 (0,003) |
| Energia Elétrica | +0,0025 (0,024) | +0,0024 (0,163) | -0,0027 (<0,001) | -0,0022 (<0,001) | -0,0029 (<0,001) |
| Construção | +0,0059 (0,002) | +0,0037 (0,321) | -0,0044 (0,256) | -0,0034 (0,405) | -0,0039 (0,245) |
| Comércio | +0,0053 (0,064) | -0,0010 (0,768) | -0,0100 (0,058) | -0,0036 (0,179) | +0,0050 (0,596) |
| Transporte Serviç | +0,0026 (0,350) | +0,0003 (0,921) | -0,0077 (<0,001) | -0,0049 (<0,001) | -0,0076 (<0,001) |
| Textil | +0,0050 (0,003) | +0,0064 (0,151) | -0,0041 (0,007) | -0,0035 (0,027) | -0,0028 (0,106) |
| Siderur & Metalur | +0,0082 (<0,001) | +0,0035 (0,419) | -0,0011 (0,507) | +0,0012 (0,194) | -0,0013 (0,530) |
| Veiculos e peças | +0,0066 (0,036) | -0,0034 (0,667) | -0,0126 (0,185) | -0,0078 (0,346) | -0,0124 (0,263) |
| Petróleo e Gas | +0,0433 (0,186) | +0,0426 (0,029) | -0,0173 (0,143) | -0,0059 (0,100) | -0,0177 (0,107) |
| Alimentos e Beb | +0,0023 (0,419) | +0,0027 (0,521) | -0,0021 (0,167) | -0,0025 (0,090) | -0,0015 (0,281) |
| Química | +0,0119 (<0,001) | +0,0007 (0,905) | -0,0044 (0,020) | -0,0026 (0,142) | -0,0044 (0,073) |
| Software e Dados | +0,0258 (0,072) | +0,0191 (0,069) | +0,0024 (0,637) | -0,0043 (0,283) | +0,0038 (0,554) |
| Outros setores | +0,0107 (0,014) | -0,0001 (0,985) | -0,0048 (0,004) | -0,0018 (0,528) | -0,0019 (0,458) |

## FCL/AT — MAE e ganho sobre o Naïve por setor (Passo 2)

Ganho = 1 − MAE_modelo / MAE_Naïve.

| Setor | n prev. | n emp. | Naïve | Média hist. | OLS | RF | XGB | LGBM | Ganho Média hist. | Ganho OLS | Ganho RF | Ganho XGB | Ganho LGBM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Outros | 758 | 107 | 0,0838 | 0,0840 | 0,0780 | 0,0716 | 0,0732 | 0,0732 | -0,2% | 6,9% | 14,6% | 12,7% | 12,7% |
| Energia Elétrica | 473 | 61 | 0,0742 | 0,0730 | 0,0672 | 0,0619 | 0,0624 | 0,0603 | 1,6% | 9,5% | 16,6% | 15,9% | 18,7% |
| Comércio | 288 | 44 | 0,0906 | 0,0874 | 0,0779 | 0,0742 | 0,0764 | 0,0770 | 3,6% | 14,0% | 18,0% | 15,6% | 15,0% |
| Construção | 286 | 36 | 0,0745 | 0,0783 | 0,0673 | 0,0637 | 0,0679 | 0,0677 | -5,1% | 9,7% | 14,5% | 8,9% | 9,1% |
| Transporte Serviç | 187 | 23 | 0,0720 | 0,0995 | 0,0787 | 0,0730 | 0,0741 | 0,0766 | -38,2% | -9,3% | -1,3% | -2,9% | -6,3% |
| Textil | 166 | 20 | 0,0860 | 0,0596 | 0,0688 | 0,0638 | 0,0636 | 0,0646 | 30,7% | 20,0% | 25,8% | 26,1% | 24,9% |
| Siderur & Metalur | 149 | 17 | 0,0651 | 0,0579 | 0,0544 | 0,0572 | 0,0571 | 0,0586 | 10,9% | 16,4% | 12,0% | 12,2% | 9,9% |
| Veiculos e peças | 135 | 15 | 0,0821 | 0,0724 | 0,0724 | 0,0646 | 0,0653 | 0,0670 | 11,8% | 11,8% | 21,3% | 20,4% | 18,4% |
| Petróleo e Gas | 100 | 14 | 0,0844 | 0,0849 | 0,0706 | 0,0758 | 0,0719 | 0,0717 | -0,5% | 16,4% | 10,2% | 14,8% | 15,0% |
| Alimentos e Beb | 88 | 12 | 0,0570 | 0,0558 | 0,0552 | 0,0585 | 0,0614 | 0,0607 | 2,1% | 3,2% | -2,7% | -7,7% | -6,5% |
| Software e Dados | 78 | 12 | 0,1460 | 0,1232 | 0,1242 | 0,1171 | 0,1183 | 0,1182 | 15,6% | 14,9% | 19,8% | 18,9% | 19,0% |
| Química | 73 | 9 | 0,0732 | 0,0717 | 0,0660 | 0,0646 | 0,0640 | 0,0613 | 2,0% | 9,8% | 11,8% | 12,6% | 16,2% |
| Agro e Pesca | 62 | 11 | 0,0758 | 0,0905 | 0,0716 | 0,0699 | 0,0741 | 0,0713 | -19,5% | 5,4% | 7,7% | 2,2% | 5,9% |
| Outros setores | 267 | 42 | 0,0750 | 0,0746 | 0,0650 | 0,0648 | 0,0677 | 0,0683 | 0,5% | 13,3% | 13,7% | 9,8% | 9,0% |

### FCL/AT — teste de diferença de perdas (perda absoluta) contra o Naïve, por setor

Diferença média = MAE do modelo − MAE do Naïve, por observação (negativo = modelo melhor); EP clusterizados por empresa; p-valor entre parênteses.

| Setor | Média hist. | OLS | RF | XGB | LGBM |
|---|---|---|---|---|---|
| Outros | +0,0001 (0,969) | -0,0058 (0,039) | -0,0123 (<0,001) | -0,0107 (<0,001) | -0,0107 (<0,001) |
| Energia Elétrica | -0,0012 (0,828) | -0,0070 (0,197) | -0,0123 (0,016) | -0,0118 (0,018) | -0,0138 (0,006) |
| Comércio | -0,0032 (0,632) | -0,0127 (0,017) | -0,0163 (0,004) | -0,0142 (0,007) | -0,0136 (0,024) |
| Construção | +0,0038 (0,394) | -0,0072 (0,093) | -0,0108 (0,001) | -0,0066 (0,045) | -0,0068 (0,081) |
| Transporte Serviç | +0,0275 (0,051) | +0,0067 (0,122) | +0,0009 (0,715) | +0,0021 (0,509) | +0,0045 (0,149) |
| Textil | -0,0264 (0,013) | -0,0172 (0,012) | -0,0222 (<0,001) | -0,0225 (0,003) | -0,0214 (<0,001) |
| Siderur & Metalur | -0,0071 (0,079) | -0,0107 (0,004) | -0,0078 (0,046) | -0,0079 (0,066) | -0,0064 (0,155) |
| Veiculos e peças | -0,0097 (0,398) | -0,0097 (0,196) | -0,0175 (0,051) | -0,0168 (0,067) | -0,0151 (0,094) |
| Petróleo e Gas | +0,0004 (0,970) | -0,0138 (0,140) | -0,0086 (0,443) | -0,0125 (0,282) | -0,0127 (0,211) |
| Alimentos e Beb | -0,0012 (0,832) | -0,0018 (0,699) | +0,0015 (0,787) | +0,0044 (0,398) | +0,0037 (0,473) |
| Software e Dados | -0,0228 (0,141) | -0,0217 (0,165) | -0,0289 (0,034) | -0,0276 (0,079) | -0,0277 (0,091) |
| Química | n insuficiente | n insuficiente | n insuficiente | n insuficiente | n insuficiente |
| Agro e Pesca | +0,0147 (0,247) | -0,0041 (0,428) | -0,0058 (0,283) | -0,0017 (0,764) | -0,0044 (0,340) |
| Outros setores | -0,0004 (0,951) | -0,0100 (0,025) | -0,0103 (0,026) | -0,0073 (0,107) | -0,0067 (0,114) |

## Controle setorial no benchmark — média histórica setorial × Random Forest (Passo 3)

Média histórica setorial = média da variável dependente (winsorizada com os limites do treino) no mesmo setor, nos anos de treino da rodada; setor sem histórico → média do treino.

| Alvo | Setor | n prev. | MAE Naïve | MAE Média setorial | Ganho Média setorial | MAE RF | Ganho RF |
|---|---|---|---|---|---|---|---|
| ΔLL/AT | Outros | 784 | 0,0703 | 0,0705 | -0,3% | 0,0642 | 8,8% |
| ΔLL/AT | Energia Elétrica | 475 | 0,0342 | 0,0339 | 0,7% | 0,0339 | 0,7% |
| ΔLL/AT | Comércio | 300 | 0,0615 | 0,0670 | -8,9% | 0,0582 | 5,4% |
| ΔLL/AT | Construção | 288 | 0,0841 | 0,0844 | -0,3% | 0,0784 | 6,8% |
| ΔLL/AT | Transporte Serviç | 197 | 0,0620 | 0,0634 | -2,2% | 0,0556 | 10,4% |
| ΔLL/AT | Textil | 176 | 0,0933 | 0,0952 | -2,1% | 0,0915 | 1,9% |
| ΔLL/AT | Siderur & Metalur | 165 | 0,0982 | 0,1013 | -3,2% | 0,0882 | 10,2% |
| ΔLL/AT | Veiculos e peças | 135 | 0,1795 | 0,1935 | -7,8% | 0,1610 | 10,3% |
| ΔLL/AT | Petróleo e Gas | 102 | 0,1415 | 0,2513 | -77,6% | 0,1202 | 15,1% |
| ΔLL/AT | Alimentos e Beb | 99 | 0,0511 | 0,0521 | -1,9% | 0,0483 | 5,4% |
| ΔLL/AT | Software e Dados | 91 | 0,0583 | 0,0637 | -9,3% | 0,0585 | -0,4% |
| ΔLL/AT | Química | 84 | 0,1252 | 0,1261 | -0,7% | 0,1125 | 10,2% |
| ΔLL/AT | Agro e Pesca | 69 | 0,0620 | 0,0689 | -11,1% | 0,0632 | -2,0% |
| ΔLL/AT | Outros setores | 276 | 0,0884 | 0,0952 | -7,7% | 0,0845 | 4,4% |
| ΔLL/AT | TOTAL (todas as previsões) | 3241 | 0,0763 | 0,0821 | -7,7% | 0,0708 | 7,2% |
| ΔEBITDA/AT | Outros | 742 | 0,0688 | 0,0666 | 3,2% | 0,0636 | 7,5% |
| ΔEBITDA/AT | Energia Elétrica | 458 | 0,0367 | 0,0344 | 6,3% | 0,0340 | 7,3% |
| ΔEBITDA/AT | Construção | 284 | 0,0684 | 0,0675 | 1,3% | 0,0640 | 6,4% |
| ΔEBITDA/AT | Comércio | 280 | 0,0644 | 0,0627 | 2,6% | 0,0544 | 15,5% |
| ΔEBITDA/AT | Transporte Serviç | 186 | 0,0636 | 0,0592 | 7,0% | 0,0559 | 12,1% |
| ΔEBITDA/AT | Textil | 167 | 0,0598 | 0,0600 | -0,4% | 0,0557 | 6,8% |
| ΔEBITDA/AT | Siderur & Metalur | 155 | 0,0814 | 0,0840 | -3,2% | 0,0803 | 1,4% |
| ΔEBITDA/AT | Veiculos e peças | 126 | 0,0746 | 0,0745 | 0,1% | 0,0620 | 16,9% |
| ΔEBITDA/AT | Petróleo e Gas | 99 | 0,1195 | 0,1878 | -57,2% | 0,1022 | 14,5% |
| ΔEBITDA/AT | Alimentos e Beb | 87 | 0,0364 | 0,0353 | 3,0% | 0,0343 | 5,7% |
| ΔEBITDA/AT | Química | 82 | 0,0919 | 0,0922 | -0,3% | 0,0874 | 4,8% |
| ΔEBITDA/AT | Software e Dados | 78 | 0,0752 | 0,0813 | -8,2% | 0,0775 | -3,2% |
| ΔEBITDA/AT | Outros setores | 309 | 0,0730 | 0,0747 | -2,4% | 0,0682 | 6,6% |
| ΔEBITDA/AT | TOTAL (todas as previsões) | 3053 | 0,0655 | 0,0668 | -2,0% | 0,0601 | 8,3% |
| FCL/AT | Outros | 758 | 0,0838 | 0,0861 | -2,7% | 0,0716 | 14,6% |
| FCL/AT | Energia Elétrica | 473 | 0,0742 | 0,0693 | 6,6% | 0,0619 | 16,6% |
| FCL/AT | Comércio | 288 | 0,0906 | 0,0823 | 9,1% | 0,0742 | 18,0% |
| FCL/AT | Construção | 286 | 0,0745 | 0,0692 | 7,2% | 0,0637 | 14,5% |
| FCL/AT | Transporte Serviç | 187 | 0,0720 | 0,0929 | -29,0% | 0,0730 | -1,3% |
| FCL/AT | Textil | 166 | 0,0860 | 0,0780 | 9,3% | 0,0638 | 25,8% |
| FCL/AT | Siderur & Metalur | 149 | 0,0651 | 0,0577 | 11,4% | 0,0572 | 12,0% |
| FCL/AT | Veiculos e peças | 135 | 0,0821 | 0,0769 | 6,3% | 0,0646 | 21,3% |
| FCL/AT | Petróleo e Gas | 100 | 0,0844 | 0,0896 | -6,2% | 0,0758 | 10,2% |
| FCL/AT | Alimentos e Beb | 88 | 0,0570 | 0,0650 | -14,0% | 0,0585 | -2,7% |
| FCL/AT | Software e Dados | 78 | 0,1460 | 0,1166 | 20,1% | 0,1171 | 19,8% |
| FCL/AT | Química | 73 | 0,0732 | 0,0734 | -0,4% | 0,0646 | 11,8% |
| FCL/AT | Agro e Pesca | 62 | 0,0758 | 0,0790 | -4,3% | 0,0699 | 7,7% |
| FCL/AT | Outros setores | 267 | 0,0750 | 0,0789 | -5,1% | 0,0648 | 13,7% |
| FCL/AT | TOTAL (todas as previsões) | 3110 | 0,0802 | 0,0791 | 1,4% | 0,0684 | 14,7% |

## Resumo agregado (Passo 4)

"Supera" = MAE do modelo menor que o do Naïve no setor. "Significativo" = diferença média negativa com p < 0,05 (perda absoluta, EP clusterizados), entre os setores com pelo menos 10 empresas.

| Alvo | Modelo | Setores (grupos) | Supera o Naïve | Setores testados | Supera e significativo a 5% | Pior e significativo a 5% |
|---|---|---|---|---|---|---|
| ΔLL/AT | Random Forest | 14 | 12 | 14 | 4 | 0 |
| ΔLL/AT | XGBoost | 14 | 10 | 14 | 1 | 1 |
| ΔLL/AT | LightGBM | 14 | 6 | 14 | 0 | 1 |
| ΔEBITDA/AT | Random Forest | 13 | 12 | 13 | 6 | 0 |
| ΔEBITDA/AT | XGBoost | 13 | 12 | 13 | 4 | 0 |
| ΔEBITDA/AT | LightGBM | 13 | 11 | 13 | 3 | 0 |
| FCL/AT | Random Forest | 14 | 12 | 13 | 8 | 0 |
| FCL/AT | XGBoost | 14 | 12 | 13 | 5 | 0 |
| FCL/AT | LightGBM | 14 | 12 | 13 | 4 | 0 |

**Comparações múltiplas:** foram realizados 200 testes (5 modelos × setores com ≥ 10 empresas × 3 alvos), dos quais 120 com RF, XGBoost e LightGBM; 5 combinações não foram testadas por n insuficiente. Sob a hipótese nula em todos os testes, seriam esperados cerca de 10,0 resultados significativos a 5% apenas por acaso. Os resultados não implicam relações causais.

## Limitações

- **Setores pequenos:** vários setores têm poucas previsões e poucas empresas; as métricas setoriais são instáveis e setores com menos de 60 previsões foram agrupados, o que mistura setores heterogêneos em "Outros setores".
- **Comparações múltiplas:** o número de testes (acima) eleva a probabilidade de resultados significativos por acaso.
- **Sem correção para multiplicidade:** os p-valores reportados são nominais; não foi aplicada correção (Bonferroni, Holm ou FDR).
- **Natureza descritiva:** os resultados descrevem diferenças de erro de previsão entre setores; não identificam causas nem efeitos do setor sobre o desempenho.
- **Hiperparâmetros e previsões herdados da v10:** os modelos foram otimizados para a amostra completa, e não por setor; as previsões não foram reestimadas.
- **Testes dentro do setor:** com poucas empresas, os erros-padrão clusterizados por empresa são imprecisos; por isso setores com menos de 10 empresas não foram testados.
