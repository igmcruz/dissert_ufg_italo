# -*- coding: utf-8 -*-
"""Gera RESULTADOS_V10.md a partir das tabelas de resultados_v10/ (rastreabilidade total)."""
import os, sys, json
import pandas as pd, numpy as np
OUT = sys.argv[1]; T = os.path.join(OUT, 'tabelas')
rd = lambda f, **k: pd.read_csv(os.path.join(T, f), **k)
ALVOS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
MOD = ['Naive', 'MediaHist', 'OLS', 'RandomForest', 'XGBoost', 'LightGBM']
NOME = {'Naive': 'Naïve', 'MediaHist': 'Média histórica', 'OLS': 'OLS', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM'}

def md(df, fmt=None, idx=False):
    df = df.copy()
    if idx: df = df.reset_index()
    fmt = fmt or {}
    def f(c, v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v): return '–'
            return format(v, fmt.get(c, '.4f'))
        return str(v)
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns) + '\n'
    return head + '\n'.join('| ' + ' | '.join(f(c, v) for c, v in zip(df.columns, r)) + ' |' for r in df.itertuples(index=False)) + '\n'

L = []
A = L.append
A('# Resultados v10 — correções da banca\n')
A('Gerado automaticamente por `gerar_md.py` a partir de `resultados_v10/tabelas/`. Cada número aqui tem origem em um CSV do pipeline `pipeline_v10.py`.\n')
A('![Fluxograma do método](figuras/fluxograma_metodo.png)\n')
A('## 1. Amostra\n'); A(md(rd('funil_amostra.csv'), {'Obs. empresa-ano': '.0f', 'Empresas': '.0f'}))
log = open(os.path.join(OUT, 'log_execucao.txt'), encoding='utf-8').read()
for line in log.splitlines():
    if line.startswith('empresas sem observacao') or line.startswith('diagnostico') or line.startswith('mediana Receita'):
        A(f'- `{line}`')
A('')
A('## 2. Estatística descritiva das variáveis dependentes\n')
A(md(rd('descritivas_alvos.csv'), {'n': '.0f'}))
A('![Distribuição das variáveis dependentes](figuras/distribuicao_alvos.png)\n')
A('## 3. QP1 — Desempenho preditivo fora da amostra (cenário principal: winsorização 1%/99% no treino)\n')
A('MAE, RMSE, R²oos e skill = médias das 9 rodadas (dp = desvio-padrão entre rodadas); _pool = todas as previsões empilhadas. Skill = 1 − erro do modelo / erro do Naïve.\n')
for t, n in ALVOS.items():
    m = rd(f'metricas_{t}.csv', index_col=0).reindex(MOD); m.index = [NOME[i] for i in m.index]; m.index.name = 'Modelo'
    A(f'### {n}\n'); A(md(m[['MAE', 'MAE_dp', 'RMSE', 'RMSE_dp', 'R2_OOS', 'Skill_MAE', 'Skill_MSE', 'MAE_pool', 'RMSE_pool', 'R2_OOS_pool']], idx=True))
A('![MAE por rodada](figuras/mae_por_rodada.png)\n'); A('![Ganho sobre o Naïve](figuras/skill_vs_naive.png)\n')
A('### Testes de diferença de perdas (EP clusterizados por empresa; diferença < 0 = modelo melhor que a referência)\n')
tp = rd('testes_perdas.csv'); tp['Modelo'] = tp['Modelo'].map(NOME); tp['Referencia'] = tp['Referencia'].map(NOME)
A(md(tp[['Alvo', 'Referencia', 'Modelo', 'Perda', 'Dif_media', 't', 'p_valor']], {'Dif_media': '.5f', 't': '.2f', 'p_valor': '.3f'}))
A('## 4. Condições de fronteira (MAE das previsões fora da amostra)\n')
c = rd('condicoes_mae.csv'); c = c.rename(columns=NOME)
for dim, titulo in [('Periodo', 'Período'), ('Governanca', 'Segmento de listagem'), ('Resultado_t', 'Lucro × prejuízo em t'), ('SetorTop', 'Setor')]:
    A(f'### {titulo}\n'); A(md(c[c['Dimensao'] == dim].drop(columns='Dimensao'), {'n': '.0f'}))
A('## 5. Sensibilidade ao tratamento de valores extremos (previsões empilhadas)\n')
s = rd('sensibilidade_outliers.csv'); s['Modelo'] = s['Modelo'].map(NOME)
A(md(s.sort_values(['Alvo', 'Cenario']), {'n': '.0f'}))
A('## 6. Financeiras × não financeiras (ΔLL/AT; especificação comum com 6 preditores e hiperparâmetros fixos)\n')
g = rd('grupos_financeiras.csv'); g['Modelo'] = g['Modelo'].map(NOME); A(md(g, {'n': '.0f', 'empresas': '.0f'}))
A('## 7. Variável dependente da v9 (ΔLL/|LL|) — comparação\n')
p = rd('metricas_Y_PCT_v9.csv', index_col=0); p.index = [NOME[i] for i in p.index]; p.index.name = 'Modelo'
A(md(p[['MAE', 'RMSE', 'R2_OOS', 'Skill_MAE', 'MAE_pool', 'RMSE_pool']], idx=True))
A('## 8. OLS em painel (amostra completa; efeitos fixos de setor e ano; EP clusterizados por empresa)\n')
A(md(rd('ols_painel.csv'), {'n': '.0f', 'p_valor': '.3f', 'R2': '.3f'}))
A('## 9. QP2 — SHAP (previsões fora da amostra, modelo de gradient boosting com menor MAE)\n')
rho = rd('shap_spearman_entre_alvos.csv', index_col=0)
for t, n in ALVOS.items():
    sh = rd(f'shap_{t}.csv', index_col=0).head(10); sh.index.name = 'Variável'
    A(f'### {n}\n'); A(md(sh, idx=True)); A(f'![SHAP {n}](figuras/shap_{t}.png)\n')
for line in log.splitlines():
    if 'estab' in line: A(f'- Estabilidade do ranking entre rodadas (Spearman médio): `{line}`')
A('\nCorrelação de Spearman entre os rankings SHAP das três variáveis dependentes:\n'); A(md(rho, idx=True))
A('## 10. QP3 — DoWhy exploratório\n')
A('![DAGs](figuras/dags_dowhy.png)\n')
A(md(rd('dowhy_exploratorio.csv'), {'n': '.0f'}))
open(os.path.join(OUT, 'RESULTADOS_V10.md'), 'w', encoding='utf-8').write('\n'.join(L))
print('ok')
