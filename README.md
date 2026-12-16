# Machine Learning na previsão do desempenho econômico-financeiro

Código e resultados da dissertação de mestrado *Machine Learning na previsão do desempenho econômico-financeiro: evidências de modelos de gradient boosting em empresas não financeiras da B3* (PPGCONT/UFG, 2026).

**Autor:** Ítalo Guilherme Maurício Cruz · **Orientador:** Prof. Dr. Moisés Ferreira da Cunha

## O que o estudo faz

Compara XGBoost, LightGBM, Random Forest, OLS, regressões regularizadas, regressão na mediana, previsão ingênua (Naïve) e média histórica na previsão, um ano à frente, de três medidas escaladas pelo ativo total: variação do lucro líquido (ΔLL/AT), variação do EBITDA (ΔEBITDA/AT) e fluxo de caixa livre (FCL/AT). Dados anuais do Economatica, 2010–2025; validação temporal em janela expansiva com 9 rodadas (previsões de 2017 a 2025); explicação com SHAP; análise causal exploratória com DoWhy.

## Estrutura

| Pasta / arquivo | Conteúdo |
|---|---|
| `src/v10/pipeline_v10.py` | Pipeline principal: painel, amostra, modelos, métricas, testes, painel OLS, SHAP e DoWhy |
| `src/v10/analise_setor.py` | Análise por setor (reaproveita as previsões) |
| `src/v10/analise_y_bruto.py` | Avaliação contra a variável dependente sem winsorização |
| `src/v10/analise_inferencia.py` | Inferência por médias anuais, agrupamentos e correção de multiplicidade |
| `src/v10/benchmarks_v10.py` | Benchmarks lineares (reversão à média, Ridge, Lasso, Elastic Net, regressão na mediana) |
| `src/v10/robustez2.py` | Reestimações: perda absoluta, sem segmento de listagem, indicador de PL ≤ 0, sem Accruals/AT, SHAP do Random Forest |
| `src/v10/fluxograma.py`, `src/v10/gerar_md.py` | Figura do desenho metodológico e relatório |
| `resultados_v10/` | Tabelas, figuras e previsões do cenário principal |
| `resultados_v10_setor/`, `resultados_v10_y_bruto/`, `resultados_v10_inferencia/`, `resultados_v10_benchmarks/`, `resultados_v10_robustez2/` | Saídas de cada verificação |
| `docs/` | Histórico de decisões, fórmulas e resultados |

## Como reproduzir

1. Python 3.11 ou superior. Instale as dependências:
   ```
   pip install -r requirements.txt
   ```
2. Coloque a planilha do Economatica na raiz com o nome `economatica Atualizado.xlsx` (ver "Dados").
3. Rode, na raiz do repositório e nesta ordem:
   ```
   python src/v10/pipeline_v10.py "economatica Atualizado.xlsx" resultados_v10
   python src/v10/analise_setor.py .
   python src/v10/analise_y_bruto.py .
   python src/v10/analise_inferencia.py .
   python src/v10/benchmarks_v10.py .
   python src/v10/robustez2.py .
   ```
   Cada script de verificação reaproveita as previsões do pipeline principal e confere, por travas de integridade, se reproduz os resultados originais antes de calcular qualquer coisa nova. Semente fixa: 42.

## Dados

Os dados brutos foram extraídos do Economatica, base de acesso licenciado, e **não são redistribuídos** neste repositório. Para reproduzir, é necessário extrair as mesmas variáveis (ativo total, patrimônio líquido, lucro líquido, lucro bruto, EBITDA, receita, caixa, estoques, passivo circulante, dívida bruta, FCL, Capex, setor e segmento de listagem), em base anual consolidada, 2010–2025, para todas as companhias listadas na B3, inclusive as canceladas.

## Uso de inteligência artificial

O código e o texto foram desenvolvidos com apoio de ferramentas de IA generativa (Gemini, Claude, Perplexity e Antigravity), sob supervisão do autor, conforme a seção 3.13 da dissertação.

## Citação

Cruz, Í. G. M. (2026). *Machine Learning na previsão do desempenho econômico-financeiro: evidências de modelos de gradient boosting em empresas não financeiras da B3* (Dissertação de Mestrado). Programa de Pós-Graduação em Contabilidade, Universidade Federal de Goiás.
