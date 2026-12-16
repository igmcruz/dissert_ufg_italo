# Histórico Unificado da Dissertação — Ítalo Guilherme Maurício Cruz

**Programa:** PPGCONT/UFG — Mestrado em Contabilidade (Controladoria e Finanças, LP2)
**Orientador:** Prof. Dr. Moisés Ferreira da Cunha
**Banca de qualificação:** Prof. Dr. Ricardo Limongi (UFG, externo) · Profa. Dra. Aleteia Cruz (interna) · Prof. Dr. Moisés Ferreira da Cunha (orientador)

| | Versão de qualificação (v9) | Versão corrigida (v10) |
|---|---|---|
| **Título** | Inteligência Artificial na Previsão de Desempenho Corporativo: evidências de modelos de Gradient Boosting para empresas não financeiras da B3 | Machine Learning na Previsão do Desempenho Econômico-Financeiro: evidências de modelos de Gradient Boosting em empresas não financeiras da B3 |
| **Variável dependente** | Variação percentual do lucro líquido, ΔLL/\|LL\| | ΔLL/AT, ΔEBITDA/AT e FCL/AT (com o mesmo peso) |
| **Referências de comparação** | OLS (baseline) e Random Forest (benchmark) | Naïve e média histórica (benchmarks ingênuos), OLS (baseline linear), Random Forest (ensemble não-boosting) |
| **Causalidade** | DoWhy confirmatório | DoWhy exploratório, com DAG e estimandos explícitos |
| **Arquivo** | `v9 Enviar Dissertação Base - Ítalo Cruz.md` (intacto) | `v10 Enviar Dissertação Base - Ítalo Cruz.md` |

Este documento une três fontes: o diário do pipeline (`HISTORICO.md`, iterações 1 a 11), a banca de qualificação (transcrição `S154461232300613X.txt` e parecer escrito do Prof. Ricardo, `parecer.docx`) e o diário das correções (`HISTORICO_CORRECOES_BANCA.md`, passos 0 a 3). As fórmulas e os resultados completos estão em `FORMULAS_E_RESULTADOS.md`.

---

## Sumário

1. [Linha do tempo](#1-linha-do-tempo)
2. [Fase 1 — Projeto original: escolha das empresas e desenho inicial](#2-fase-1--projeto-original-escolha-das-empresas-e-desenho-inicial)
3. [Fase 2 — Desenvolvimento do pipeline (iterações 1 a 11)](#3-fase-2--desenvolvimento-do-pipeline-iterações-1-a-11)
4. [Fase 3 — Banca de qualificação](#4-fase-3--banca-de-qualificação)
5. [Fase 4 — Correções pós-banca (passos 0 a 3)](#5-fase-4--correções-pós-banca-passos-0-a-3)
6. [Resultado final e comparação v9 × v10](#6-resultado-final-e-comparação-v9--v10)
7. [Matriz de rastreabilidade: sugestão da banca → correção](#7-matriz-de-rastreabilidade-sugestão-da-banca--correção)
8. [Pendências](#8-pendências)
9. [Mapa de arquivos](#9-mapa-de-arquivos)

---

## 1. Linha do tempo

```mermaid
flowchart LR
    A["Projeto v9<br/>(dissertação base)"] --> B["Iterações 1-4<br/>jul/2026: pipeline,<br/>auditoria, revisão simulada"]
    B --> C["Iterações 5-11<br/>jul-ago/2026: 5/95 + IQR,<br/>H1 rejeitada, DoWhy"]
    C --> D["Banca de<br/>qualificação"]
    D --> E["Passo 0<br/>04/11/2026: inventário<br/>e nova extração"]
    E --> F["Passo 1<br/>título e<br/>introdução"]
    F --> G["Passo 2<br/>reprocessamento,<br/>cap. 4 e 5"]
    G --> H["Passo 3<br/>metodologia<br/>reescrita"]
```

| Data | Etapa | Marco |
|---|---|---|
| 14/07/2026 | Iterações 1–4 | Estrutura do projeto, cache, auditoria (correção de bug de winsorização e duplicação de classes), revisão por pares simulada |
| 30/07/2026 | Iterações 5–10 | Winsorização 5%/95% + IQR; H1 rejeitada; SHAP e DoWhy realinhados; IC 95% dos ATEs |
| 05/08/2026 | Iteração 11 | Testes de Diebold-Mariano (HLN) e diagnóstico de outliers (BR Home 2017; Lojas Quero-Quero 2024) |
| — | Banca | Qualificação com Moisés, Ricardo Limongi e Aleteia Cruz |
| 04/11/2026 | Passo 0 | Checklist da banca; inventário; nova planilha do Economatica; parecer do Ricardo; livro de Hyndman |
| 04/11/2026 | Passo 1 | Decisões do Ítalo; criação da v10; novo título e nova Introdução |
| 04/11/2026 | Passo 2 | Pipeline v10 completo; capítulos 4 e 5 |
| 04/11/2026 | Passo 3 | Metodologia reescrita; Chen et al. (2022) conferido; Hyperband retirado |
| 08/11/2026 | Consolidação | Este histórico unificado e o arquivo de fórmulas e resultados |

---

## 2. Fase 1 — Projeto original: escolha das empresas e desenho inicial

### 2.1 Escolha das empresas (versão de qualificação)

| Critério | Decisão na v9 | Justificativa apresentada |
|---|---|---|
| População | Companhias abertas não financeiras listadas na B3 | Instituições financeiras seguem normas próprias e têm estrutura de capital e rentabilidade com lógica distinta |
| Período | 2010–2025 | 2010 = adoção plena das IFRS/CPC (Lima, 2011; Houqe et al., 2012); horizonte inclui COVID e ciclo de juros |
| Seleção | Não probabilística, intencional: empresas com dados completos e série mínima de dois exercícios consecutivos | Necessidade de construir preditores em *t* e alvo em *t*+1 |
| Governança | Prevista como controle (Novo Mercado, N2, N1, Básico) | Qualidade da informação difere entre segmentos — **não foi implementada na v9** |
| Fonte | Economatica (`economatica.xlsx`: 1.285 linhas × 167 colunas) | — |

**Variáveis disponíveis na base original:** ativo total (AT), patrimônio líquido (PL), lucro líquido (LL), lucro bruto (LB), EBITDA, caixa e equivalentes (EECX), estoques (EST), dívida total bruta (DTB), passivo circulante (PC), preço (P), setor Economatica e situação.
**Ausentes:** receita líquida, FCO, Capex, EBIT, segmento de listagem e setor financeiro (a base já não continha bancos, o que impedia a comparação de grupos).

### 2.2 Desenho inicial (v9)

- **Variável dependente:** $\Delta LL\% = (LL_{t+1} - LL_t)/|LL_t|$.
- **12 preditores (proxies):** ROA, ROE, LL/LB, EBITDA/AT, liquidez imediata, LB/AT, estoques/AT, endividamento total, dívida/PL, caixa/AT, variação do LB e variação do LL defasada (ADR 0002, pela falta de receita e FCO).
- **Modelos:** XGBoost e LightGBM (foco), Random Forest ("benchmark") e OLS ("baseline").
- **Validação:** janela expansiva com 10 rodadas (treino 2010–2014 → teste 2015 … teste 2024/2025).
- **Otimização:** Optuna/TPE, com Hyperband descrito no texto (não implementado).
- **Explicabilidade e causalidade:** SHAP (global e local) e DoWhy para "distinguir relações causais de correlacionais".
- **Hipótese única (H1):** gradient boosting tem menor RMSE e MAE do que o RF e o OLS.

---

## 3. Fase 2 — Desenvolvimento do pipeline (iterações 1 a 11)

| Iteração | Data | O que foi feito | Resultado / decisão |
|---|---|---|---|
| 1 | 14/07 | Estrutura do repositório (`CLAUDE.md`, `src/ml/`, `requirements.txt`) a partir do `Artigo_BL` | Biblioteca modular: dados, modelos, explicabilidade, causalidade |
| 2 | 14/07 | Cache do painel em `data/processados/painel_limpo.parquet`; opção `--reprocessar` | Etapa de dados de ~3–4 s para < 1,5 s |
| 3 | 14/07 | **Auditoria:** (i) bug de winsorização (`limits=[0.01, 0.99]` cortava 99% da cauda) corrigido para clipagem por quantis 1%/99% por setor ajustada no treino; (ii) painel deduplicado por empresa-ano (7.350 → **4.249** obs.; classes ON/PN/Unit duplicavam ~42%); (iii) features renomeadas para as proxies calculáveis; (iv) SHAP fora da amostra; repositório GitHub criado | O R² de 0,87 anterior era **artefato de vazamento**. Resultado honesto: R²oos ≈ −0,004 (OLS) a −0,059 (LGBM); RMSE ~38 dominado pela cauda do alvo |
| 4 | 14/07 | Revisão por pares simulada (3 pareceres + editorial) | Revisões maiores: texto contradizia as tabelas; método ≠ implementação (governança ausente, Hyperband não usado); alvo instável; falta de inferência; resumo vazio |
| 5 | 30/07 | Winsorização **5%/95%** por setor + exclusão por **1,5×IQR** | OLS: RMSE 24,93, MAE 4,21, R²oos **0,0012**; RF: R²oos −0,0041; XGB −0,0035; LGBM −0,0024 |
| 6 | 30/07 | Capítulos 4 e 5 realinhados aos resultados reais | **H1 rejeitada:** o OLS manteve o menor erro |
| 7 | 30/07 | SHAP ↔ DoWhy alinhados (LL/LB e caixa/AT); ranking SHAP mudou após o IQR | ROA caiu de 1º para 5º: a importância anterior vinha dos denominadores próximos de zero |
| 8 | 30/07 | Semente fixa nos refutadores; IC 95% dos ATEs; linguagem causal suavizada | 11/11 testes aprovados |
| 9 | 30/07 | Interpretação dos ATEs corrigida | Nenhum ATE significativo a 95% (todos os IC contêm zero) |
| 10 | 30/07 | Nota amostral da causalidade (N = 1.958 após IQR e casos completos) | 4.249 → 1.958 obs. (−54%) |
| 11 | 05/08 | Diebold-Mariano (HLN) e teste-t pareado; diagnóstico empresa a empresa | XGB × OLS: diferença significativa no MAE (p = 0,0062, a favor do OLS) e equivalência no RMSE; BR Home (2017, y = −471) e Lojas Quero-Quero (2024, y = −1.110) explicavam 65% e 82% do RMSE das rodadas |

**Estado levado à banca:** OLS com o menor erro, R²oos entre −0,004 e 0,001 para todos os modelos, H1 rejeitada, ATEs não significativos, amostra de 1.958 observações após a exclusão de extremos.

---

## 4. Fase 3 — Banca de qualificação

### 4.1 Avaliação geral

- **Pontos fortes elogiados (mantidos):** validação temporal com janela expansiva sem vazamento, fundamentação teórica, salvaguardas econométricas, alto detalhamento e reprodutibilidade, código documentado e honestidade no relato do resultado negativo.
- **Questão central (Ricardo):** o texto dizia estudar a avaliação de empresas, mas testava a previsão da variação do lucro; e a causalidade ampliava o escopo sem identificação.
- **Questão central (Aleteia):** o resultado não respondia à pergunta de pesquisa.
- **Itens obrigatórios para o orientador (🔴):** (1) novo título; (2) testar FCL e lucro operacional como variável dependente; (3) comparar grupos (financeiras × não financeiras); (4) tratar a questão temporal/COVID; (5) decidir sobre o baseline linear × não linear.

### 4.2 Sugestões por tema (transcrição)

| Tema | Sugestões |
|---|---|
| Título e conceitos | Trocar "Inteligência Artificial" por "Machine Learning" e "desempenho corporativo" por "desempenho econômico-financeiro"; coerência título ↔ texto; rever a definição de IA; considerar "mercados emergentes"; mapear periódicos-alvo |
| Problema e hipótese | Reformular o problema; retirar a premissa de que a IA "torna mais eficiente"; reduzir o tom de "a IA salva"; separar H1 em H1a, H1b…; reescrever a lacuna ("ninguém fez" não é lacuna); alinhar problema ↔ método |
| Variável dependente | Testar FCL e lucro operacional; justificar pela literatura; problema de sinal com prejuízo; base próxima de zero; escala/porte; verificar se o resultado ruim decorre da variável |
| Amostra e outliers | Rodar sem tratamento; mostrar quem foi excluído; considerar crises e COVID; uniformizar o período (2010–2025 × 2015–2024) |
| Modelos e métricas | Decidir sobre o OLS; incluir benchmark ingênuo (média/mediana); justificar as famílias de modelos; discutir o R² baixo; discutir MAE × RMSE; OLS com efeitos fixos e EP clusterizados; porte como controle |
| Controles e grupos | Governança e setor: incluir ou tirar do referencial; comparar financeiras × não financeiras |
| SHAP e causalidade | Atenuar a linguagem causal (*Causal Inference: The Mixtape*, Cunningham); endogeneidade construtiva da margem líquida no DoWhy; SHAP explica a previsão, não a causa; rever o argumento da "caixa-preta" |
| Contribuições | Organizar as contribuições; amarrar os resultados à literatura; assumir o resultado negativo |
| Forma | Atualizar referências; ~15 referências não citadas; tirar adjetivos; metodologia no passado; fluxograma; citar o GitHub; reduzir o tamanho |

### 4.3 Parecer escrito do Prof. Ricardo Limongi

**Comentários principais:**

| # | Comentário | Recomendação |
|---|---|---|
| 1 | Problema fala de avaliação de empresas; o método testa previsão do lucro | Reposicionar como previsão de desempenho **ou** testar o erro de valuation |
| 2 | "Qualquer ganho" na previsão → menor erro de avaliação não é automático | Tratar como proposição, não como consequência |
| 3 | Integração comparação + SHAP + DoWhy parece encadeamento de técnicas | Três perguntas de pesquisa subordinadas ao objetivo |
| 4 | Contribuição é aplicada/metodológica, não teórica | Separar contribuições: contábil, metodológica, empírica e prática |
| 5 | Ball & Brown e Beaver não explicam por que *t* prevê *t*+1 | Explicitar o mecanismo teórico |
| 6 | ΔLL% instável com base próxima de zero ou troca de sinal | Justificar e testar alternativas (escala por ativos, ROA, EBITDA) |
| 7 | Winsorização 5/95 + IQR pode mudar o fenômeno | Sensibilidade com e sem exclusão de extremos |
| 8 | DAG e software não produzem identificação | Reduzir afirmações causais ou justificar cada DAG |
| 9 | Tratamentos (ROE, FCO) não são manipuláveis | Explicitar estimando, tratamento, resultado, confundidores, mediadores e *colliders* |
| 10 | Risco de ler SHAP como causa | Separar importância preditiva, explicação da previsão e causalidade |
| 11 | Faltam benchmarks econômicos simples | Persistência, passeio aleatório, lucro anterior |
| 12 | Hipótese pressupõe superioridade do ML | Formulação simétrica: sob quais condições há ganho |
| 13 | Contexto brasileiro só como delimitação | Transformá-lo em mecanismo/condição de fronteira |
| 14 | Contribuição para múltiplos não operacionalizada | Incluir a etapa ou posicionar como *earnings forecasting for valuation* |
| 15 | O resultado negativo pode ser a principal contribuição | Explorar por que a complexidade não gera ganho |

**Comentários secundários:** tempo verbal; revisão linguística ("perssiste", concordância); "DoWhy.."; padrão de citações; definir *earnings*; hierarquia IA → ML → algoritmos; RF ≠ gradient boosting (título × objetivo); Benchmark × Baseline; "Desempenho Preditivo dos Modelos" no plural; resumo técnico demais; especificar "superior ao acaso"; definir "Teoria da Informação Contábil"; diagrama do pipeline e DAG; revisar referências cruzadas e pontuação ("1968;Ou", "direção.Trabalhos").

**Referência indicada:** Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (cap. 5): benchmarks simples, MAE × RMSE, erros escalados, *skill score* e validação com origem móvel.

---

## 5. Fase 4 — Correções pós-banca (passos 0 a 3)

### Passo 0 — Inventário e nova extração (04/11/2026)

- Checklist da banca extraído da transcrição (`CHECKLIST_BANCA.md`).
- Faltavam dados: setor financeiro, receita, FCO/Capex/FCL, EBIT e segmento de listagem → roteiro de nova extração no Economatica.
- **Nova planilha** (`economatica Atualizado.xlsx`: 1.419 tickers × 237 colunas, 2010–2025):

| Item | Situação |
|---|---|
| Setor financeiro | ✅ 134 tickers de Finanças e Seguros + 3 fundos |
| Empresas canceladas | ✅ incluídas |
| Receita, FCL, Capex, segmento de listagem | ✅ |
| EBIT | ❌ ausente → EBITDA como lucro operacional |
| Escalas | Capex em reais e receita de 2010 em reais → convertidos para milhares |

- Recebidos: parecer do Ricardo (`parecer.docx`), capítulo de Hyndman (`Naive.odt`), artigo de Chen et al. (2022) (`SSRN-id3741015.pdf`).

### Passo 1 — Decisões do Ítalo, título e Introdução

| Tema | Decisão |
|---|---|
| Valuation | Caminho (a): estudo de previsão de desempenho; valuation como aplicação potencial |
| DoWhy | Mantido, como análise causal exploratória |
| Título | Sugestão do Moisés |
| Arquivo | v10 criada; v9 intacta |
| Lucro operacional | EBITDA |
| Variáveis dependentes | ΔLL/AT, ΔEBITDA/AT e FCL/AT com o mesmo peso |
| Random Forest | Ensemble não-boosting; benchmarks = Naïve e média histórica; baseline = OLS |

**Introdução reescrita:** valuation como etapa posterior; mecanismo *t* → *t*+1 (persistência e reversão à média; *accruals* × caixa); hierarquia IA → ML; *earnings* definido; benchmarks ingênuos; contexto brasileiro como condição de fronteira; problema simétrico; QP1–QP3; lacuna e quatro contribuições. Referências novas: Fama & French (2000); Freeman, Ohlson & Penman (1982); Hyndman & Athanasopoulos (2021); Sloan (1996).

### Passo 2 — Reprocessamento, Resultados e Considerações Finais

- **Novo pipeline:** `src/v10/pipeline_v10.py`, `gerar_md.py` e `fluxograma.py`; saídas em `resultados_v10/` (22 tabelas, 8 figuras, `RESULTADOS_V10.md`).
- **Escolha final das empresas (v10):**

| Etapa | Obs. empresa-ano | Empresas |
|---|---|---|
| Empresas-ano possíveis 2011–2024 | 8.540 | 610 |
| Com ativo total e lucro líquido em *t* | 6.107 | 587 |
| Excluídas financeiras e fundos | 5.560 | 538 |
| Ativo total ≥ R$ 10 milhões | 5.250 | 518 |
| Com dados de *t*−1 | 5.110 | 513 |
| Final ΔLL/AT · ΔEBITDA/AT · FCL/AT | 4.953 · 4.649 · 4.737 | 496 · 470 · 479 |

  146 das 513 empresas não têm observação em 2024 (saída/cancelamento), o que reduz o viés de sobrevivência.
- **H1** substituída por **H1a, H1b e H1c** (simétricas); **capítulo 4** (oito seções, 11 tabelas, figuras 3–9) e **capítulo 5** inseridos.

### Passo 3 — Metodologia reescrita

- Capítulo 3 no passado e alinhado ao código: fluxograma (Figura 2), Quadro 1 com os 21 preditores, fórmulas dos alvos e das métricas, testes à la Diebold-Mariano, SHAP fora da amostra e DoWhy exploratório com três estimandos.
- **Hyperband retirado** (nunca foi implementado).
- Chen et al. (2022) conferido no PDF: AUC de 67,5% a 68,7% contra 50% de um palpite aleatório; superam a regressão logística e os analistas. Incluído o argumento do passeio aleatório (Gerakos & Gramacy, 2013).
- Referências novas: Cunningham (2021); Diebold & Mariano (1995).

---

## 6. Resultado final e comparação v9 × v10

### 6.1 Resposta às perguntas de pesquisa

| Pergunta | Resposta |
|---|---|
| **QP1 — Qual modelo prevê melhor?** | O Random Forest foi o único a superar o Naïve e o OLS nas três variáveis e nas duas perdas (ganho de MAE de 7,3%, 8,3% e 14,9%). XGBoost e LightGBM não superam o Naïve em ΔLL/AT (**H1a não suportada**) e o superam em ΔEBITDA/AT e FCL/AT na perda absoluta (**H1b e H1c parcialmente suportadas**). O ganho se concentra nas empresas com prejuízo e desaparece com a exclusão por IQR ou com o conjunto reduzido de preditores. |
| **QP2 — Quais informações explicam as previsões?** | O nível e a variação recente da própria medida (ROA, EBITDA/AT, FCL/AT), os *accruals* e o Capex. Rankings estáveis entre rodadas (Spearman 0,69–0,74) e diferentes entre lucro e caixa (0,18). |
| **QP3 — Há evidência causal identificada?** | Não. Capex → ΔEBITDA (+0,0056 por dp), endividamento → ΔLL (−0,0297 por dp) e NM/N2 → ΔLL (+0,0119) passam nos testes de refutação, mas não controlam confundidores não observados. |

### 6.2 v9 × v10

| Indicador | v9 (qualificação) | v10 (corrigida) |
|---|---|---|
| Observações | 4.249 → 1.958 após IQR (−54%) | 4.649–4.953 (sem exclusão; winsorização 1%/99%) |
| Melhor R²oos | 0,0012 (OLS) | 0,24 (RF, FCL/AT); 0,19 (RF, ΔLL/AT) |
| Modelo vencedor | OLS | Random Forest |
| OLS × Naïve | Não testado | OLS pior que o Naïve em ΔLL/AT e ΔEBITDA/AT |
| Variável da v9 com dados novos | — | MAE = 1,83 × o lucro anterior; nenhum modelo supera o Naïve |
| Causalidade | ATEs não significativos, com linguagem causal | Efeitos estáveis, tratados como não identificados |
| Conclusão | "Gradient boosting não supera o OLS" | "A complexidade algorítmica não gera valor por si só: o ganho depende da variável dependente, da informação e da estrutura não linear (empresas com prejuízo)" |

---

## 7. Matriz de rastreabilidade: sugestão da banca → correção

Legenda: ✅ atendido · 🟡 parcialmente atendido · ⏳ pendente. Seções referem-se à v10.

| # | Sugestão | Origem | Como foi atendida | Onde | Status |
|---|---|---|---|---|---|
| 1 | Trocar IA por ML e "desempenho corporativo" | Banca 🔴 | Título do Moisés | Capa | ✅ |
| 2 | Coerência título ↔ texto | Banca | Introdução e capítulos 3–5 reescritos; 2.2 ainda enfatiza avaliação | Cap. 1, 3, 4, 5 | 🟡 |
| 3 | Rever a definição de IA | Banca, Ricardo sec. 6 | Hierarquia IA → ML → algoritmos na Introdução; seção 2.3 não revista | Cap. 1 | 🟡 |
| 4 | "Mercados emergentes" e periódicos-alvo | Banca | Não incluído no título (decisão pelo título do Moisés) | — | ⏳ |
| 5 | Reformular problema, premissa e tom | Banca, Ricardo 1, 2 | Problema simétrico; valuation como aplicação | Cap. 1 | ✅ |
| 6 | Separar a hipótese | Banca | H1a, H1b, H1c, com critério de suporte | 2.6, 3.10 | ✅ |
| 7 | Reescrever a lacuna | Banca | Lacuna = falta de evidência sobre ganho incremental frente a referências simples | Cap. 1 | ✅ |
| 8 | Três perguntas de pesquisa | Ricardo 3 | QP1–QP3, cada uma ligada a uma etapa | Cap. 1, 3.1 | ✅ |
| 9 | Contribuições em quatro tipos | Ricardo 4 | Contábil, metodológica, empírica e prática | Cap. 1, 5 | ✅ |
| 10 | Mecanismo teórico *t* → *t*+1 | Ricardo 5 | Persistência, reversão à média e *accruals*; testado no painel | Cap. 1, 4.6 | ✅ |
| 11 | Testar FCL e lucro operacional | Banca 🔴 | ΔEBITDA/AT e FCL/AT | 3.5, 4.2 | ✅ |
| 12 | Justificar a variável dependente; sinal; base perto de zero | Banca, Ricardo 6 | Diagnóstico (30,5% prejuízo, 17,9% troca de sinal); escala pelo AT | 3.5, 4.1 | ✅ |
| 13 | Escala/porte | Banca | Alvos ÷ AT; Tamanho como preditor | 3.4, 3.5 | ✅ |
| 14 | Verificar se o resultado ruim decorre da variável | Banca | Variável da v9 reprocessada | 4.5 | ✅ |
| 15 | Rodar sem tratamento; sensibilidade a outliers | Banca, Ricardo 7 | Três cenários | 3.6, 4.4 | ✅ |
| 16 | Mostrar quem foi excluído | Banca | Funil da amostra; sem a lista de empresas por setor | 4.1 | 🟡 |
| 17 | Crises e COVID | Banca 🔴 | MAE por período e por rodada | 4.2, 4.3 | ✅ |
| 18 | Uniformizar o período | Banca | 2010–2025 (dados), 2017–2025 (previsões); resumo ainda vazio | Cap. 3 | 🟡 |
| 19 | Decidir sobre o OLS | Banca 🔴 | OLS mantido como baseline (Hess et al., 2023) | 3.8.2 | ✅ |
| 20 | Benchmark ingênuo | Banca, Ricardo 11 | Naïve e média histórica; *skill*; testes de perdas | 3.8.1, 4.2 | ✅ |
| 21 | Justificar as famílias de modelos | Banca | Bagging × boosting; RF como ensemble não-boosting | 3.8 | ✅ |
| 22 | R² baixo vs. literatura | Banca | Comparado com a v9 e com Chen et al. (AUC); falta R² de referência na literatura | 4.2 | 🟡 |
| 23 | MAE × RMSE | Banca | Mediana × média (Hyndman) | 3.10, 4.2 | ✅ |
| 24 | OLS em painel com EF e EP clusterizados | Banca (Aleteia) | EF de setor e ano; *cluster* por empresa | 3.8.2, 4.6 | ✅ |
| 25 | Porte, governança e setor como controles | Banca | Tamanho; *dummies* de setor e segmento; condições de fronteira | 3.4, 4.3 | ✅ |
| 26 | Comparar financeiras × não financeiras | Banca 🔴 | ΔLL/AT com especificação comum | 4.5 | ✅ |
| 27 | Hipótese simétrica; resultado negativo como contribuição | Ricardo 12, 15 | Problema e H1a–c simétricos; capítulo 5 | Cap. 1, 5 | ✅ |
| 28 | Contexto brasileiro como mecanismo | Ricardo 13 | Introdução e capítulo 4 (período, governança, setor); 2.5 não reescrita | Cap. 1, 4.3 | 🟡 |
| 29 | Valuation não testado | Ricardo 14 | *Earnings forecasting for valuation*; agenda futura | Cap. 1, 5 | ✅ |
| 30 | Atenuar a linguagem causal | Banca, Ricardo 8 | DoWhy exploratório; Cunningham (2021); 2.4 não revista | 3.12, 4.8 | 🟡 |
| 31 | Estimandos e DAG explícitos | Ricardo 9 | Três estimandos, Figura 9 | 3.12, 4.8 | ✅ |
| 32 | Margem líquida no DoWhy | Banca | Retirada | 3.12 | ✅ |
| 33 | SHAP ≠ causalidade | Banca, Ricardo 10 | Separação explícita | 3.11, 4.7 | ✅ |
| 34 | Argumento da "caixa-preta" | Banca | Reformulado na Introdução; 2.4 pendente | Cap. 1 | 🟡 |
| 35 | Fluxograma e DAG | Banca, Ricardo sec. 13 | Figuras 2 e 9 | 3.1, 4.8 | ✅ |
| 36 | Metodologia no passado | Banca, Ricardo sec. 1 | Capítulo 3 reescrito | Cap. 3 | ✅ |
| 37 | RF × título; Benchmark × Baseline | Ricardo sec. 7, 8 | RF como ensemble não-boosting; funções explicadas | 3.8 | ✅ |
| 38 | "Superior ao acaso" | Ricardo sec. 11 | AUC de Chen et al. conferida no PDF | Cap. 1 | ✅ |
| 39 | Definir *earnings* e Teoria da Informação Contábil | Ricardo sec. 5, 12 | Definidos | Cap. 1 | ✅ |
| 40 | Revisão linguística e de citações | Ricardo sec. 2–4, 14 | Corrigidos nos capítulos 1, 3, 4 e 5; capítulo 2 pendente | — | 🟡 |
| 41 | Adjetivos | Banca | Retirados nos capítulos reescritos | — | 🟡 |
| 42 | GitHub | Banca | Repositório citado em 3.1 e 4 | 3.1 | ✅ |
| 43 | Atualizar referências e ~15 não citadas | Banca (Aleteia) | Aguardando o documento da Aleteia | — | ⏳ |
| 44 | Resumo simplificado | Ricardo sec. 10 | Resumo e abstract ainda vazios | — | ⏳ |
| 45 | Reduzir o tamanho | Banca | — | — | ⏳ |

**Placar:** 31 ✅ · 10 🟡 · 4 ⏳.

---

## 8. Pendências

1. Resumo e abstract (simples, com a contribuição em destaque e o período uniforme).
2. Listas de figuras, tabelas e quadros.
3. Referencial teórico: 2.3 (definição de IA), 2.4 (caixa-preta, SHAP e causalidade), 2.5 (contexto brasileiro como mecanismo) e revisão de adjetivos e citações.
4. Documento da Profa. Aleteia → referências não citadas.
5. Palavras-chave com "mercados emergentes" e definição dos periódicos-alvo com o Moisés.
6. Lista das empresas excluídas por setor (complemento da Tabela 1).
7. Redução do tamanho do texto ("o bom é inimigo do ótimo").

---

## 9. Mapa de arquivos

| Arquivo / pasta | Conteúdo |
|---|---|
| `v9 Enviar Dissertação Base - Ítalo Cruz.md` | Versão de qualificação (intacta) |
| `v10 Enviar Dissertação Base - Ítalo Cruz.md` | Versão corrigida |
| `S154461232300613X.txt` | Transcrição da banca |
| `parecer.docx` | Parecer escrito do Prof. Ricardo |
| `CHECKLIST_BANCA.md` | Checklist extraído da transcrição |
| `HISTORICO.md` | Diário do pipeline (iterações 1–11) |
| `HISTORICO_CORRECOES_BANCA.md` | Diário das correções (passos 0–3) |
| `HISTORICO_UNIFICADO.md` | Este documento |
| `FORMULAS_E_RESULTADOS.md` | Fórmulas e resultados completos |
| `economatica.xlsx` / `economatica Atualizado.xlsx` | Base original / base da v10 |
| `src/ml/`, `src/run_pipeline.py` | Pipeline da v9 |
| `src/v10/` | Pipeline da v10 |
| `resultados/` | Resultados da v9 |
| `resultados_v10/` | Resultados da v10 (tabelas, figuras, `RESULTADOS_V10.md`) |
| `Naive.odt`, `SSRN-id3741015.pdf` | Hyndman (cap. 5) e Chen et al. (2022) |
