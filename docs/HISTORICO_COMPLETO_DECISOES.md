# Histórico completo e registro de decisões — dissertação PPGCONT/UFG

**Autor:** Ítalo Guilherme Maurício Cruz · **Orientador:** Prof. Dr. Moisés Ferreira da Cunha
**Banca de qualificação:** Prof. Dr. Ricardo Limongi (externo), Profa. Dra. Aleteia Cruz (interna) e orientador
**Título (v10):** *Machine Learning na previsão do desempenho econômico-financeiro: evidências de modelos de gradient boosting em empresas não financeiras da B3*

Este documento registra, em ordem, **o que foi escolhido, por que, em que momento e com base em qual evidência**, do projeto original até a versão final revisada. Ele complementa `HISTORICO_UNIFICADO.md` (iterações 1–11, banca e passos 0–3) e `FORMULAS_E_RESULTADOS.md` (fórmulas e resultados), e acrescenta as etapas posteriores a 08/11/2026 (análise por setor, testes de robustez e reescrita da v10).

> **Como ler.** A seção 2 resume as fases. A seção 3 é o registro de decisões (uma linha por escolha, com o momento em que foi tomada). A seção 4 diz o que foi decidido **depois** de conhecer os resultados do cenário principal, o que importa para avaliar o risco de ajuste a posteriori. As seções 5 a 8 trazem resultados, limitações, reprodução e uso de IA.

---

## 1. Linha do tempo

```mermaid
flowchart LR
    A["Fase 1<br/>Projeto v9<br/>desenho inicial"] --> B["Fase 2<br/>Pipeline<br/>iterações 1-11<br/>jul-ago/2026"]
    B --> C["Fase 3<br/>Banca de<br/>qualificação"]
    C --> D["Fase 4<br/>Correções pós-banca<br/>passos 0-3 (v10)<br/>04/11/2026"]
    D --> E["Fase 5<br/>Revisão crítica e<br/>análises adicionais<br/>08/11/2026"]
    E --> F["Fase 6<br/>Reescrita da v10<br/>revisada e entrega<br/>08-15/11/2026"]
```

| Data | Fase | Marco |
|---|---|---|
| 14/07/2026 | 2 | Iterações 1–4: estrutura do repositório, cache do painel, **auditoria** (bug de winsorização, duplicação de classes de ações) e revisão por pares simulada |
| 30/07/2026 | 2 | Iterações 5–10: winsorização 5%/95% + IQR; H1 rejeitada; SHAP e DoWhy realinhados; IC 95% dos ATEs |
| 05/08/2026 | 2 | Iteração 11: testes de Diebold–Mariano (HLN); diagnóstico de outliers (BR Home 2017; Lojas Quero-Quero 2024) |
| — | 3 | Banca de qualificação |
| 04/11/2026 | 4 | Passos 0–3: inventário, nova extração do Economatica, decisões do autor, v10, novo pipeline, capítulos 3–5 |
| 08/11/2026 | 4 | Passo 4: consolidação (`HISTORICO_UNIFICADO.md`, `FORMULAS_E_RESULTADOS.md`) |
| 08/11/2026 (manhã) | 5 | Análise por setor e benchmark de média histórica setorial |
| 08/11/2026 (tarde) | 5 | Parecer crítico simulado; testes de robustez: y bruto (14:24), inferência (14:29), benchmarks (15:14) |
| 08/11/2026 | 6 | `Dissertacao_v10_revisada.md` e, depois, a v2 com os resultados de robustez |
| 15/11/2026 | 6 | Versão `.docx` no molde de formatação da v9 |

---

## 2. Resumo das fases

### Fase 1 — Projeto original (v9, versão de qualificação)

- **Pergunta:** o *gradient boosting* (XGBoost, LightGBM) prevê melhor que o Random Forest e o OLS a variação percentual do lucro líquido de empresas não financeiras da B3?
- **Dados:** Economatica (`economatica.xlsx`, 1.285 linhas × 167 colunas), 2010–2025.
- **Desenho:** alvo ΔLL/|LL|; 12 preditores; janela expansiva com 10 rodadas; Optuna/TPE; SHAP; DoWhy com leitura causal; hipótese única H1.
- **Limitações já conhecidas do desenho:** receita, FCO, Capex, EBIT, segmento de listagem e financeiras ausentes da base; governança e Hyperband descritos no texto, mas não implementados.

### Fase 2 — Desenvolvimento do pipeline (iterações 1 a 11)

- A **auditoria de 14/07** mostrou que o R² de 0,87 inicial era artefato de vazamento. Depois da correção, o resultado honesto foi R²oos entre −0,059 e 0,001.
- A winsorização com `limits=[0.01, 0.99]` cortava 99% da cauda; foi substituída por clipagem por quantis ajustada no treino.
- O painel foi deduplicado por empresa-ano (7.350 → 4.249 observações), porque as classes ON/PN/Units duplicavam cerca de 42% das linhas.
- Em 30/07 adotou-se winsorização 5/95 + exclusão por 1,5×IQR; o OLS passou a ter o menor erro e **H1 foi rejeitada**. As Seções 4 e 5 foram reescritas para refletir o resultado negativo (ADR 0003).
- Em 05/08, o diagnóstico empresa a empresa mostrou que duas observações (BR Home 2017, y = −471; Lojas Quero-Quero 2024, y = −1.110) explicavam 65% e 82% do RMSE de suas rodadas. O alvo percentual estava mal condicionado.
- **Estado levado à banca:** OLS com o menor erro, R²oos entre −0,004 e 0,001, ATEs não significativos, 1.958 observações após exclusão de extremos.

### Fase 3 — Banca de qualificação

- **Pontos fortes:** validação temporal sem vazamento, fundamentação teórica, reprodutibilidade, honestidade ao relatar o resultado negativo.
- **Problemas centrais:** o texto falava de avaliação de empresas, mas testava a previsão do lucro; a causalidade ampliava o escopo sem identificação; o resultado não respondia à pergunta.
- **Itens obrigatórios:** novo título; testar FCL e lucro operacional; comparar financeiras × não financeiras; tratar COVID e período; decidir sobre o OLS.
- **Parecer escrito do Prof. Ricardo:** 15 comentários principais e 14 secundários, com Hyndman & Athanasopoulos (2021, cap. 5) como referência para benchmarks simples, MAE × RMSE, *skill score* e origem móvel.

### Fase 4 — Correções pós-banca (v10)

- **Passo 0 (04/11):** inventário e nova extração (1.419 tickers × 237 colunas; financeiras, canceladas, receita, FCL, Capex e segmento de listagem).
- **Passo 1 (04/11):** decisões do autor (ver registro) e reescrita do título e da Introdução.
- **Passo 2 (04/11):** `pipeline_v10.py`, 22 tabelas, 8 figuras; capítulos 4 e 5.
- **Passo 3 (04/11):** Metodologia reescrita no passado e alinhada ao código; Hyperband retirado (nunca implementado); Chen et al. (2022) conferido no PDF.
- **Resultado do cenário principal:** o Random Forest superou o Naïve e o OLS nas três variáveis (ganho de MAE 7,3%, 8,3% e 14,9%).

### Fase 5 — Revisão crítica e análises adicionais (08/11/2026)

1. **Análise por setor.** Reaproveitou as previsões (sem retreinar), com trava de integridade (18/18 combinações, diferença máxima 7,2e-12) e benchmark de média histórica setorial.
2. **Parecer crítico simulado.** Apontou: ganho do Random Forest possivelmente dependente da winsorização do alvo; inferência com erro-padrão por empresa liberal com apenas 9 anos; ausência de benchmarks lineares robustos; hipótese de perda de estimação; DoWhy sem identificação.
3. **Três testes de robustez**, executados pelo Antigravity sem retreinar os modelos já treinados e com travas de integridade:
   - **A — y bruto:** avaliação das mesmas previsões contra o alvo sem winsorização.
   - **C — inferência:** cinco métodos de p-valor e correção de multiplicidade (Holm e Benjamini–Hochberg) nas 36 comparações.
   - **B — benchmarks adicionais:** R1, R2 (reversão à média), Ridge, Lasso, Elastic Net e regressão na mediana (Q1); só os modelos lineares foram treinados.
4. **Análise local**, sem custo de créditos, a partir das previsões: testes por médias anuais com y bruto, avaliação nas observações não alteradas pela winsorização e decomposição do ganho.

### Fase 6 — Reescrita e entrega

- `Dissertacao_v10_revisada.md`: nova seção por setor (4.3, Tabela 6), parágrafos metodológicos, declaração de uso de IA (3.13), resumo/abstract, listas, correções de texto e de referências.
- `Dissertacao_v10_revisada_v2.md`: inferência por médias anuais como teste principal; novas seções 3.8.6, 4.2.1, 4.2.2 e 4.2.3 (Tabelas 5–7); hipóteses reavaliadas; conclusão reenquadrada.
- `Dissertacao_v10_revisada.docx`: mesmo conteúdo no molde de formatação da v9 (capa, margens, estilos, tabelas no padrão ABNT, sumário com campo atualizável).

---

## 3. Registro de decisões

**Legenda de momento:** **Antes** = decidida antes de conhecer os resultados do cenário principal da v10; **Depois** = decidida depois de conhecê-los, em resposta a achados ou críticas; **Confirmar** = o autor deve confirmar a ordem.

### 3.1 Dados e amostra

| ID | Decisão | Alternativas e motivo | Evidência / arquivo | Momento |
|---|---|---|---|---|
| D01 | População: companhias abertas **não financeiras** da B3; financeiras só na comparação de grupos | Incluir financeiras: normas próprias, estrutura de capital e rentabilidade com lógica distinta | Seção 3.2; `economatica Atualizado.xlsx` | Antes |
| D02 | Dados de 2010 a 2025; preditores em *t* de 2010 a 2024; alvos em *t*+1; previsões de 2017 a 2025 | 2010 = adoção plena das IFRS/CPC; horizonte inclui COVID e ciclo de juros | Seções 3.2 e 3.7 | Antes |
| D03 | Nova extração do Economatica (1.419 tickers × 237 colunas) | A base original não tinha financeiras, receita, FCO/Capex, segmento de listagem | `HISTORICO_CORRECOES_BANCA.md`, Passo 0.3 | Antes |
| D04 | Consolidar por **CNPJ** (classes ON/PN/Units viram uma observação) | Manter linhas por ticker: duplicava cerca de 42% das observações e inflava a amostra | Iteração 3 | Antes |
| D05 | Excluir observações com ativo total < R$ 10 milhões | Mantê-las: geram índices instáveis (companhias sem operação relevante) | Tabela 1 | Antes |
| D06 | Manter empresas **canceladas** | Excluí-las introduziria viés de sobrevivência; 146 das 513 empresas não têm observação em 2024 | Tabela 1 | Antes |
| D07 | **EBITDA** como medida de lucro operacional | EBIT não foi extraído; o próprio parecer cita EBITDA | Seção 3.3 | Antes |
| D08 | FCO = FCL + Capex; correção de escala (Capex e receita de 2010 em reais → milhares) | Descartar as variáveis: perderia accruals e fluxo de caixa | Passo 0.3 | Antes |

### 3.2 Variáveis, desenho e modelos

| ID | Decisão | Alternativas e motivo | Evidência / arquivo | Momento |
|---|---|---|---|---|
| D09 | Três alvos com o mesmo peso: **ΔLL/AT, ΔEBITDA/AT e FCL/AT** em *t*+1, escalados pelo ativo total de *t* | Manter ΔLL/\|LL\|: instável com base perto de zero e troca de sinal (30,5% de prejuízo; 17,9% de troca de sinal); escala por AT é o procedimento usual (Fama & French, 2000) | Seção 3.5; Tabela 2 | Antes |
| D10 | Hipóteses simétricas **H1a, H1b, H1c**, uma por alvo, com critério de suporte | H1 única pressupunha a superioridade do ML (Ricardo, comentário 12) | Seções 2.6 e 3.10 | Antes |
| D11 | Título proposto pelo orientador (terminologia *Machine Learning* e "desempenho econômico-financeiro") | Manter "Inteligência Artificial"/"desempenho corporativo" | Capa | Antes |
| D12 | **Valuation** como aplicação potencial; o estudo é de previsão de desempenho | Testar o erro de valuation (exigiria outra etapa) | Passo 1 | Antes |
| D13 | **21 preditores** em *t* (inclui FCO/AT, accruals/AT, Capex/AT, giro, margens, tamanho e prejuízo) | 12 proxies da v9: sem receita, FCO e Capex | Quadro 1 | Antes |
| D14 | Janela expansiva com **9 rodadas** (treino 2011–2015 até 2011–2023; previsões 2017–2025) | 10 rodadas da v9; origem móvel de Hyndman & Athanasopoulos | Seção 3.7 | Antes |
| D15 | Winsorização **1%/99%** por setor (≥ 30 observações; senão, limites do treino completo), limites ajustados no treino; **a mesma winsorização é aplicada ao y de teste** no cenário principal | 5/95 + IQR da v9 (reduzia a amostra em 54%, de 4.249 para 1.958); sem tratamento. [Confirmar o motivo da escolha pelo autor] | Seção 3.6; Tabela 10 | Antes (a ser confirmado: a escolha de 1/99 como principal) |
| D16 | Imputação pela mediana e `RobustScaler` ajustados no treino; **VIF só no OLS** | VIF em todos os modelos: desnecessário para árvores | Seção 3.6 | Antes |
| D17 | Referências: **Naïve** e **média histórica** (benchmarks ingênuos); **OLS** (baseline linear); **Random Forest** (ensemble não *boosting*); **XGBoost** e **LightGBM** (foco) | Só OLS e RF na v9 | Seção 3.8 | Antes |
| D18 | **Optuna/TPE**, 20 tentativas, validação no último ano do treino, critério RMSE; **Hyperband retirado** | Hyperband estava descrito mas nunca foi implementado | Seção 3.9 | Antes |
| D19 | Semente fixa (42) em todo o pipeline | Execuções não reprodutíveis | `pipeline_v10.py` | Antes |
| D20 | Métricas: MAE, RMSE, R²oos e *skill* sobre o Naïve; leitura MAE (mediana) × RMSE (média) | Só RMSE/R²: dominados por cauda pesada | Seção 3.10 | Antes |
| D21 | Testes de diferença de perdas à la Diebold–Mariano com erro-padrão **clusterizado por empresa** | Teste simples sem agrupamento | Seção 3.10 (versão v10) | Antes |
| D22 | Condições de fronteira: período (pré/COVID/pós), resultado (prejuízo × lucro), governança e setor | Só resultados agregados | Seção 4.3 | Antes |
| D23 | Cenários de sensibilidade: sem tratamento; 5/95 + IQR | Reportar só o cenário principal | Seção 4.4; Tabela 10 | Antes |
| D24 | Comparação financeiras × não financeiras com especificação comum (ΔLL/AT; 6 preditores) | Não comparar | Seção 4.5; Tabela 11 | Antes |
| D25 | Reprocessar a variável da v9 (ΔLL/\|LL\|) com os dados novos | Descartá-la sem testar | Seção 4.5; Tabela 12 | Antes |
| D26 | OLS em painel com efeitos fixos de setor e ano e erro-padrão por empresa, para ligar os resultados à persistência | Só o OLS preditivo | Seção 4.6 | Antes |
| D27 | SHAP **fora da amostra**, para XGBoost e LightGBM; ranking tratado como explicação da previsão, não como causa | SHAP no Random Forest (o melhor modelo) — **não calculado** | Seção 4.7 | Antes |
| D28 | DoWhy **exploratório**: três estimandos explícitos, sem margem líquida (compartilha o lucro com o alvo), três refutações | DoWhy confirmatório da v9 | Seção 4.8 | Antes |

### 3.3 Decisões posteriores à v10 (08/11/2026)

| ID | Decisão | Alternativas e motivo | Evidência / arquivo | Momento |
|---|---|---|---|---|
| D29 | **Análise por setor** reaproveitando as previsões; agrupar em "Setores agrupados" os setores com < 60 previsões; testes sem correção de multiplicidade (200 testes), declarados como exploratórios | Retreinar por setor (custo e sem necessidade); corrigir 200 testes (rebaixaria a análise descritiva) | `RESULTADOS_SETOR.md`; Seção 4.3, Tabela 6 | Depois |
| D30 | **Benchmark de média histórica setorial** | Só o Naïve como referência | `benchmark_setorial.csv` | Depois |
| D31 | **Teste principal: teste t sobre as 9 médias anuais** da diferença de perdas (8 g.l.); erro-padrão por empresa vira verificação | Manter erro-padrão por empresa (liberal com 9 anos); *bootstrap* por blocos de ano (artefato p = 0 com 9 blocos) | `RESULTADOS_INFERENCIA.md`; `pvalores_cinco_metodos.csv` | Depois |
| D32 | **Holm e Benjamini–Hochberg** em 36 comparações (RF, XGBoost, LightGBM × Naïve e OLS × 2 perdas × 3 alvos) | Sem correção | `pvalores_ajustados_36.csv`; `multiplicidade.csv` | Depois |
| D33 | **Avaliar também contra o y bruto** e decompor o ganho entre observações alteradas e não alteradas pela winsorização | Reportar só contra o y winsorizado | `RESULTADOS_Y_BRUTO.md`; Tabela 6 da v2 | Depois |
| D34 | Benchmarks lineares adicionais: R1, R2, Ridge, Lasso, Elastic Net e **regressão na mediana (Q1)** | Só OLS | `RESULTADOS_BENCHMARKS.md`; `previsoes_bench_*.csv` | Depois |
| D35 | Tratar o **Random Forest como achado exploratório**, não como hipótese | Reformular as hipóteses para incluí-lo (seria ajuste a posteriori) | Seção 4.2 | Depois |
| D36 | **Não retreinar** os modelos com perda absoluta ou de Huber; registrar como limitação e trabalho futuro | Retreinar (custo de créditos de execução) | Seções 4.9 e 5 | Depois |
| D37 | **Reenquadrar a conclusão:** ganho real, modesto e condicional; robusto em FCL/AT e, na perda absoluta, em ΔEBITDA/AT; frágil em ΔLL/AT | Manter "o RF supera o Naïve e o OLS em tudo" | Capítulo 5 | Depois |
| D38 | Declaração de uso de ferramentas de IA (seção 3.13) | Omitir | Seção 3.13 | Depois |
| D39 | `.docx` no molde de formatação da v9 | Entregar só o `.md` | `Dissertacao_v10_revisada.docx` | Depois |

---

## 4. O que foi decidido antes e depois de conhecer os resultados

Para avaliar o risco de ajuste a posteriori ("graus de liberdade do pesquisador"):

- **Antes do cenário principal da v10 (D01–D28):** população, período, alvos, preditores, rodadas, modelos, métricas e testes foram definidos a partir da banca, do parecer escrito e da literatura (Hyndman & Athanasopoulos; Chen et al.; Hess et al.), não dos resultados dos novos modelos. A v9, porém, tinha resultados negativos conhecidos, e a escolha de manter ΔLL/AT como um dos alvos e de reprocessar a variável da v9 veio da banca.
- **Depois (D29–D37):** inferência por médias anuais, correção de multiplicidade, avaliação contra y bruto, benchmarks lineares e a análise por setor foram decididos **depois** de ver o cenário principal e em resposta à revisão crítica. O texto declara essa ordem, e esses resultados devem ser lidos como verificações de robustez, não como testes pré-especificados.
- **Pontos a confirmar pelo autor:** (i) se a winsorização 1/99 como cenário principal foi escolhida antes ou depois de ver os resultados dos cenários de sensibilidade; (ii) o momento exato em que o conjunto de preditores e o número de tentativas do Optuna foram fixados.

---

## 5. Resultados finais (resumo)

### 5.1 Cenário principal (previsões empilhadas, 2017–2025)

| Variável | Ganho de MAE do Random Forest sobre o Naïve | Observação |
|---|---|---|
| ΔLL/AT | 7,3% | XGBoost e LightGBM não superam o Naïve |
| ΔEBITDA/AT | 8,3% | XGBoost supera o Naïve na perda absoluta |
| FCL/AT | 14,9% | XGBoost e LightGBM superam o Naïve nas duas perdas |

### 5.2 Verificações de robustez

| Verificação | Resultado |
|---|---|
| Inferência (médias anuais) | Nove comparações significativas com erro-padrão por empresa deixam de sê-lo; 16 das 36 permanecem significativas após Benjamini–Hochberg e 4 após Holm |
| y bruto | Ganho do RF cai para 3,8% (ΔLL/AT), 4,7% (ΔEBITDA/AT) e 10,0% (FCL/AT); segue significativo na perda absoluta |
| Decomposição pela winsorização | Em ΔLL/AT, 74% da redução de MAE vem de cerca de 3% das observações (as limitadas); em ΔEBITDA/AT, 46%; em FCL/AT, o ganho vem das observações não limitadas |
| Benchmarks lineares | R1, R2 e as regressões regularizadas por mínimos quadrados não superam o Naïve nas variações do resultado; a regressão na mediana é o melhor benchmark simples (ganho de 2,6%, 7,1% e 14,6%) |
| RF × regressão na mediana | Sem diferença significativa (p = 0,110; 0,125; 0,885) |
| Consistência entre anos | RF vence o Naïve em 8, 9 e 9 dos 9 anos |
| Setor | RF supera o Naïve em 12 de 14 setores (ΔLL/AT e FCL/AT) e em 12 de 13 (ΔEBITDA/AT); a média histórica setorial não reproduz o ganho |

### 5.3 Respostas às perguntas de pesquisa

- **QP1:** o ganho de modelos de árvores sobre o Naïve é real, mas modesto e condicional; não se distingue de uma regressão na mediana.
- **QP2:** as previsões se apoiam sobretudo no nível e na variação recente da própria medida de desempenho (ROA, EBITDA/AT, FCL/AT), em accruals e em Capex; em ΔLL/AT, parte da importância do ROA é definicional.
- **QP3:** não há identificação causal; os efeitos estimados são estáveis nas refutações, mas não controlam confundidores não observados.

---

## 6. Limitações e pendências

**Limitações assumidas no texto**

- Nove anos de previsão limitam o poder dos testes.
- O treino dos modelos de *boosting* usa perda quadrática, enquanto a avaliação principal usa perda absoluta; o efeito não foi testado.
- Não há previsões de analistas como referência.
- O SHAP não foi calculado para o Random Forest.
- Os parâmetros do Ridge e do Lasso atingiram o limite da grade.
- A análise por setor tem 200 testes sem correção e poucos grupos em alguns setores.

**Pendências**

1. Escolher se o título mantém "gradient boosting" ou passa a "modelos baseados em árvores de decisão".
2. Completar ou substituir as referências incompletas (Jiang et al. 2023, Costa 1994, Santos & Santos 2005, Lima 2011) e remover ou citar as 16 referências não citadas.
3. Inserir as figuras que dependem de arquivos da pasta `resultados_v10/figuras/` (distribuição dos alvos, SHAP e DAG).
4. Calcular o p-valor da regressão na mediana contra o Naïve (Tabela 6 da v2).
5. Incluir o Random Forest na Tabela 9 (setores) e enxugar o Capítulo 2 e a seção do DoWhy.
6. Escrever os agradecimentos e atualizar o sumário no editor de texto.
7. Lista das empresas excluídas por setor (complemento da Tabela 1) e documento da Profa. Aleteia sobre as referências.

---

## 7. Reprodução

Ordem sugerida de execução (todos os scripts reaproveitam as previsões ou o pipeline sem modificá-los):

| Etapa | Script | Saída |
|---|---|---|
| 1. Pipeline principal | `src/v10/pipeline_v10.py` | `resultados_v10/` (tabelas, figuras, `RESULTADOS_V10.md`) |
| 2. Relatório e fluxograma | `src/v10/gerar_md.py`, `src/v10/fluxograma.py` | `RESULTADOS_V10.md`; figura do desenho metodológico |
| 3. Análise por setor | `src/v10/analise_setor.py` | `RESULTADOS_SETOR.md`, `mae_por_setor.csv`, `benchmark_setorial.csv` |
| 4. Avaliação contra y bruto | `src/v10/analise_y_bruto.py` | `resultados_v10_y_bruto/`, `RESULTADOS_Y_BRUTO.md` |
| 5. Inferência corrigida | `src/v10/analise_inferencia.py` | `resultados_v10_inferencia/`, `RESULTADOS_INFERENCIA.md` |
| 6. Benchmarks adicionais | `src/v10/benchmarks_v10.py` | `resultados_v10_benchmarks/`, `RESULTADOS_BENCHMARKS.md` |

**Travas de integridade** (cada etapa para se uma falhar):

- reconstrução do painel reproduz `y` e `MediaHist` das previsões (diferença máxima ≤ 1e-9);
- MAE recalculado reproduz `metricas_<alvo>.csv` (tolerância 5e-4);
- a Tabela 4 da v10 é replicada antes de aplicar os novos métodos de inferência (diferença máxima da média ≤ 1e-6; p-valores iguais em 3 casas decimais).

**Observação técnica conhecida:** na etapa de inferência, a avaliação contra y bruto (passo 6) deve usar o arquivo `y_bruto_<alvo>.csv` de cada alvo; revisar essa leitura antes de reexecutar.

---

## 8. Uso de ferramentas de inteligência artificial

Foram usados Gemini, Claude, Perplexity e Antigravity como apoio à busca bibliográfica, à revisão crítica, à escrita de código e à organização do texto, sempre sob supervisão do autor, que definiu as perguntas, as decisões metodológicas, e verificou os resultados e as referências. A declaração formal consta na seção 3.13 da dissertação. As decisões listadas neste documento são do autor, em diálogo com o orientador e a banca.

---

## 9. Mapa de arquivos

| Arquivo / pasta | Conteúdo |
|---|---|
| `v9 Enviar Dissertação Base - Ítalo Cruz.md/.docx` | Versão de qualificação (intacta) |
| `Dissertacao_v10_revisada.md`, `Dissertacao_v10_revisada_v2.md` | Versão corrigida e versão com robustez |
| `Dissertacao_v10_revisada.docx` | Versão final no molde de formatação da v9 |
| `HISTORICO.md` | Diário do pipeline (iterações 1–11) |
| `HISTORICO_CORRECOES_BANCA.md` | Diário das correções (passos 0–4) |
| `HISTORICO_UNIFICADO.md` | Linha do tempo, banca, v9 × v10 e matriz de rastreabilidade |
| `HISTORICO_COMPLETO_DECISOES.md` | Este documento |
| `FORMULAS_E_RESULTADOS.md` | Fórmulas e resultados completos |
| `ATUALIZACAO_ANALISE_SETOR_E_REVISAO_V10.md`, `ATUALIZACAO_V2_RESULTADOS_ROBUSTEZ.md` | Registro das mudanças do texto após a análise por setor e após a robustez |
| `PROMPTS_ANTIGRAVITY_v10_robustez.md` | Roteiros dos testes A, C e B |
| `economatica.xlsx` / `economatica Atualizado.xlsx` | Base original / base da v10 |
| `src/ml/`, `src/run_pipeline.py`, `resultados/` | Pipeline e resultados da v9 |
| `src/v10/`, `resultados_v10/` | Pipeline e resultados da v10 |
| `resultados_v10_y_bruto/`, `resultados_v10_inferencia/`, `resultados_v10_benchmarks/` | Saídas dos testes de robustez |
