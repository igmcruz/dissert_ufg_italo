# -*- coding: utf-8 -*-
"""Analise adicional de controle por setor sobre a v10 (somente leitura dos resultados da v10).

Uso: python src/v10/analise_setor.py <raiz_do_projeto>

- Reaproveita as previsoes fora da amostra de resultados_v10/tabelas/previsoes_<alvo>.csv (sem retreino).
- Trava de integridade: MAE pooled por modelo e alvo deve reproduzir resultados_v10/tabelas/metricas_<alvo>.csv
  (tolerancia 0,0005); se falhar, o script para.
- Media historica setorial: exige a variavel dependente do treino de cada rodada, que nao esta nas previsoes;
  o painel e reconstruido a partir do Excel com a mesma logica do pipeline_v10.py (somente dados, sem modelos),
  e a reconstrucao e validada contra as colunas 'y' e 'MediaHist' das previsoes.
- Nao cria figuras, nao roda SHAP, DoWhy nem Optuna. Escreve apenas em resultados_v10_setor/.
"""
import os, re, sys, time
import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

T0 = time.time()
ROOT = sys.argv[1]
SRC = os.path.join(ROOT, 'resultados_v10', 'tabelas')
OUT = os.path.join(ROOT, 'resultados_v10_setor'); TAB = os.path.join(OUT, 'tabelas')
os.makedirs(TAB, exist_ok=True)
ALVOS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
MOD = ['Naive', 'MediaHist', 'OLS', 'RandomForest', 'XGBoost', 'LightGBM']
ML = ['RandomForest', 'XGBoost', 'LightGBM']
NOME = {'Naive': 'Naïve', 'MediaHist': 'Média histórica', 'OLS': 'OLS', 'RandomForest': 'Random Forest',
        'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM', 'MediaSetorial': 'Média hist. setorial'}
MIN_PREV, MIN_EMP, TOL, AT_MIN = 60, 10, 0.0005, 10_000

# ------------------------------------------------------------ Passo 1: fonte e trava
P = {t: pd.read_csv(os.path.join(SRC, f'previsoes_{t}.csv')) for t in ALVOS}
trava = []
for t in ALVOS:
    ref = pd.read_csv(os.path.join(SRC, f'metricas_{t}.csv'), index_col=0)
    for m in MOD:
        mae = float(np.mean(np.abs(P[t]['y'] - P[t][m])))
        trava.append(dict(Alvo=ALVOS[t], Modelo=NOME[m], MAE_pool_recalculado=mae, MAE_pool_v10=float(ref.loc[m, 'MAE_pool']),
                          Diferenca=mae - float(ref.loc[m, 'MAE_pool'])))
trava = pd.DataFrame(trava); trava['OK'] = trava['Diferenca'].abs() <= TOL
trava.to_csv(os.path.join(TAB, 'trava_integridade.csv'), index=False)
if not trava['OK'].all():
    print(trava[~trava['OK']].to_string()); sys.exit('TRAVA DE INTEGRIDADE FALHOU - analise interrompida')
print('trava OK; diferenca maxima absoluta =', trava['Diferenca'].abs().max())

# ------------------------------------------------------------ Painel (mesma logica do pipeline_v10.py, so dados)
VARMAP = {'Ativo Tot': 'AT', 'Lucro Liquido': 'LL', 'EBITDA': 'EBITDA', 'FCL': 'FCL'}
def ano_da_coluna(s):
    m = re.search(r'(20\d{2})', s)
    if m: return int(m.group(1))
    m = re.search(r'DAEFA (\d{2})', s) or re.search(r'31Dez(\d{2})', s)
    return 2000 + int(m.group(1)) if m else None
raw = pd.read_excel(os.path.join(ROOT, 'economatica Atualizado.xlsx'), header=3)
raw.columns = [str(c) for c in raw.columns]
col = lambda pref: next(c for c in raw.columns if c.startswith(pref))
raw = raw.replace('-', np.nan)
valmap = {c: (VARMAP[c.split('\n')[0].strip()], ano_da_coluna(c)) for c in raw.columns
          if c.split('\n')[0].strip() in VARMAP and not c.endswith('.1') and ano_da_coluna(c)}
raw['firm'] = raw[col('CNPJ')].fillna(raw['Nome']).astype(str)
lg = raw.melt(id_vars=['firm'], value_vars=list(valmap), var_name='col', value_name='v')
lg['var'] = lg['col'].map(lambda c: valmap[c][0]); lg['Ano'] = lg['col'].map(lambda c: valmap[c][1])
lg['v'] = pd.to_numeric(lg['v'], errors='coerce'); lg = lg.dropna(subset=['v'])
pan = lg.groupby(['firm', 'Ano', 'var'])['v'].first().unstack('var')
meta = raw.rename(columns={col('Setor\nEconomatica'): 'Setor'}).groupby('firm')[['Setor']].first()
full = pd.MultiIndex.from_product([pan.index.get_level_values('firm').unique(), range(2010, 2026)], names=['firm', 'Ano'])
pan = pan.reindex(full).reset_index().merge(meta, left_on='firm', right_index=True, how='left')
pan = pan.sort_values(['firm', 'Ano']).reset_index(drop=True); g = pan.groupby('firm')
for v in ['AT', 'LL']: pan[v + '_lag'] = g[v].shift(1)
for v in ['LL', 'EBITDA', 'FCL']: pan[v + '_lead'] = g[v].shift(-1)
pos = lambda s: s.where(s > 0)
pan['Y_LL'] = (pan['LL_lead'] - pan['LL']) / pos(pan['AT'])
pan['Y_EBITDA'] = (pan['EBITDA_lead'] - pan['EBITDA']) / pos(pan['AT'])
pan['Y_FCL'] = pan['FCL_lead'] / pos(pan['AT'])
for t in ALVOS: pan[t] = pan[t].replace([np.inf, -np.inf], np.nan)
NF = pan[pan['Ano'].between(2011, 2024) & pan['AT'].notna() & pan['LL'].notna() & ~pan['Setor'].isin(['Finanças e Seguros', 'Fundos'])
         & (pan['AT'] >= AT_MIN) & pan['AT_lag'].notna() & pan['LL_lag'].notna()].copy()

def lim_setor(tr, c, p=(0.01, 0.99), min_grupo=30):
    lc = {'__g__': (tr[c].quantile(p[0]), tr[c].quantile(p[1]))}
    for s, gr in tr.groupby('Setor'):
        if gr[c].notna().sum() >= min_grupo: lc[s] = (gr[c].quantile(p[0]), gr[c].quantile(p[1]))
    return lc
def winsor(df, c, lc):
    lo = df['Setor'].map(lambda s: lc.get(s, lc['__g__'])[0]).astype(float)
    hi = df['Setor'].map(lambda s: lc.get(s, lc['__g__'])[1]).astype(float)
    return df[c].clip(lower=lo, upper=hi)

# ------------------------------------------------------------ Passo 3 (calculo): media historica setorial
valid = []
for t in ALVOS:
    df = NF[NF[t].notna()]
    rows = []
    for T in sorted(P[t]['Ano'].unique()):
        tr = df[df['Ano'] < T].copy(); te = df[df['Ano'] == T].copy()
        lc = lim_setor(tr, t); tr[t] = winsor(tr, t, lc); te[t] = winsor(te, t, lc)
        ms = tr.groupby('Setor')[t].mean(); mf = tr.groupby('firm')[t].mean()
        rows.append(pd.DataFrame({'firm': te['firm'].values, 'Ano': T, 'y_rec': te[t].values,
                                  'MediaSetorial': te['Setor'].map(ms).fillna(tr[t].mean()).values,
                                  'MediaHist_rec': te['firm'].map(mf).fillna(tr[t].mean()).values}))
    R = pd.concat(rows)
    n0 = len(P[t]); P[t] = P[t].merge(R, on=['firm', 'Ano'], how='left')
    assert len(P[t]) == n0, 'chave firm-Ano duplicada'
    valid.append(dict(Alvo=ALVOS[t], n_previsoes=n0, n_sem_correspondencia=int(P[t]['y_rec'].isna().sum()),
                      max_abs_dif_y=float((P[t]['y'] - P[t]['y_rec']).abs().max()),
                      max_abs_dif_MediaHist=float((P[t]['MediaHist'] - P[t]['MediaHist_rec']).abs().max())))
valid = pd.DataFrame(valid); valid.to_csv(os.path.join(TAB, 'validacao_painel_reconstruido.csv'), index=False)
print(valid.to_string())
if (valid['n_sem_correspondencia'] > 0).any() or (valid[['max_abs_dif_y', 'max_abs_dif_MediaHist']] > 1e-9).any().any():
    sys.exit('RECONSTRUCAO DO PAINEL NAO REPRODUZ AS PREVISOES DA v10 - analise interrompida')

# ------------------------------------------------------------ Passo 2: por setor
def teste(gr, m):
    d = np.abs(gr['y'] - gr[m]) - np.abs(gr['y'] - gr['Naive'])
    r = sm.OLS(d.values, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(gr['firm'])[0]})
    return float(r.params[0]), float(r.pvalues[0])

agrup, set_rows, test_rows, b3_rows = [], [], [], []
for t, nome in ALVOS.items():
    df = P[t].copy()
    cnt = df['Setor'].value_counts()
    peq = sorted(cnt[cnt < MIN_PREV].index)
    for s in peq: agrup.append(dict(Alvo=nome, Setor_agrupado=s, n_previsoes=int(cnt[s])))
    df['Grupo'] = np.where(df['Setor'].isin(peq), 'Outros setores', df['Setor'])
    ordem = [s for s in cnt.index if s not in peq] + (['Outros setores'] if peq else [])
    for s in ordem:
        gr = df[df['Grupo'] == s]; n_emp = gr['firm'].nunique()
        row = dict(Alvo=nome, Setor=s, n_previsoes=len(gr), n_empresas=n_emp)
        mae = {m: float(np.mean(np.abs(gr['y'] - gr[m]))) for m in MOD + ['MediaSetorial']}
        for m in MOD: row[f'MAE_{m}'] = mae[m]
        for m in MOD[1:]: row[f'Ganho_{m}_pct'] = 100 * (1 - mae[m] / mae['Naive'])
        set_rows.append(row)
        for m in MOD[1:]:
            tr_ = dict(Alvo=nome, Setor=s, Modelo=NOME[m], n_previsoes=len(gr), n_empresas=n_emp)
            if n_emp < MIN_EMP:
                tr_.update(Dif_media=np.nan, p_valor=np.nan, Status='n insuficiente')
            else:
                dmed, p = teste(gr, m); tr_.update(Dif_media=dmed, p_valor=p, Status='testado')
            test_rows.append(tr_)
        b3_rows.append(dict(Alvo=nome, Setor=s, n_previsoes=len(gr), MAE_Naive=mae['Naive'],
                            MAE_MediaSetorial=mae['MediaSetorial'], Ganho_MediaSetorial_pct=100 * (1 - mae['MediaSetorial'] / mae['Naive']),
                            MAE_RandomForest=mae['RandomForest'], Ganho_RandomForest_pct=100 * (1 - mae['RandomForest'] / mae['Naive'])))
    # linha agregada do benchmark setorial (todas as previsoes)
    b3_rows.append(dict(Alvo=nome, Setor='TOTAL (todas as previsões)', n_previsoes=len(df), MAE_Naive=float(np.mean(np.abs(df['y'] - df['Naive']))),
                        MAE_MediaSetorial=float(np.mean(np.abs(df['y'] - df['MediaSetorial']))),
                        Ganho_MediaSetorial_pct=100 * (1 - np.mean(np.abs(df['y'] - df['MediaSetorial'])) / np.mean(np.abs(df['y'] - df['Naive']))),
                        MAE_RandomForest=float(np.mean(np.abs(df['y'] - df['RandomForest']))),
                        Ganho_RandomForest_pct=100 * (1 - np.mean(np.abs(df['y'] - df['RandomForest'])) / np.mean(np.abs(df['y'] - df['Naive'])))))
agrup = pd.DataFrame(agrup, columns=['Alvo', 'Setor_agrupado', 'n_previsoes']); agrup.to_csv(os.path.join(TAB, 'setores_agrupados.csv'), index=False)
setor = pd.DataFrame(set_rows); setor.to_csv(os.path.join(TAB, 'mae_por_setor.csv'), index=False)
testes = pd.DataFrame(test_rows); testes.to_csv(os.path.join(TAB, 'testes_por_setor.csv'), index=False)
b3 = pd.DataFrame(b3_rows); b3.to_csv(os.path.join(TAB, 'benchmark_setorial.csv'), index=False)

# ------------------------------------------------------------ Passo 4: resumo
res = []
for nome in ALVOS.values():
    S = setor[setor['Alvo'] == nome]; Tt = testes[testes['Alvo'] == nome]
    for m in ML:
        sup = S[S[f'MAE_{m}'] < S['MAE_Naive']]['Setor']
        tm = Tt[Tt['Modelo'] == NOME[m]]
        sig = tm[(tm['Status'] == 'testado') & (tm['p_valor'] < 0.05) & (tm['Dif_media'] < 0) & tm['Setor'].isin(sup)]
        sig_pior = tm[(tm['Status'] == 'testado') & (tm['p_valor'] < 0.05) & (tm['Dif_media'] > 0)]
        res.append(dict(Alvo=nome, Modelo=NOME[m], n_setores=len(S), setores_supera_Naive=len(sup),
                        setores_testados=int((tm['Status'] == 'testado').sum()), supera_e_significativo_5pct=len(sig),
                        pior_e_significativo_5pct=len(sig_pior)))
res = pd.DataFrame(res); res.to_csv(os.path.join(TAB, 'resumo_agregado.csv'), index=False)
n_testes = int((testes['Status'] == 'testado').sum()); n_testes_ml = int(((testes['Status'] == 'testado') & testes['Modelo'].isin([NOME[m] for m in ML])).sum())
pd.DataFrame([dict(testes_realizados_total=n_testes, testes_realizados_RF_XGB_LGBM=n_testes_ml,
                   testes_nao_realizados_n_insuficiente=int((testes['Status'] != 'testado').sum()),
                   falsos_positivos_esperados_5pct_sob_H0_total=0.05 * n_testes)]).to_csv(os.path.join(TAB, 'multiplicidade.csv'), index=False)
elapsed = time.time() - T0

# ------------------------------------------------------------ Relatorio .md (somente a partir dos CSVs)
rd = lambda f: pd.read_csv(os.path.join(TAB, f))
def f4(x): return '–' if pd.isna(x) else f'{x:.4f}'.replace('.', ',')
def f1(x): return '–' if pd.isna(x) else f'{x:.1f}%'.replace('.', ',')
def fp(x): return '–' if pd.isna(x) else ('<0,001' if x < 0.001 else f'{x:.3f}'.replace('.', ','))
def tab(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows) + '\n'
tv, va, ag, st, te, bb, rs, mu = (rd('trava_integridade.csv'), rd('validacao_painel_reconstruido.csv'), rd('setores_agrupados.csv'), rd('mae_por_setor.csv'),
                                  rd('testes_por_setor.csv'), rd('benchmark_setorial.csv'), rd('resumo_agregado.csv'), rd('multiplicidade.csv'))
L = ['# Análise adicional — controle por setor (v10)\n',
     f'- **Data:** {time.strftime("%d/%m/%Y %H:%M")}',
     '- **Fonte das previsões:** arquivos reaproveitados `resultados_v10/tabelas/previsoes_Y_LL.csv`, `previsoes_Y_EBITDA.csv` e `previsoes_Y_FCL.csv` (previsões fora da amostra das 9 rodadas, anos previstos 2017–2025, cenário principal de winsorização 1%/99%). **Nenhum modelo foi retreinado.**',
     f'- **Trava de integridade (Passo 1d):** {"APROVADA" if tv["OK"].all() else "REPROVADA"} — MAE pooled recalculado para {len(tv)} combinações modelo × alvo; diferença absoluta máxima em relação a `metricas_<alvo>.csv` = {tv["Diferenca"].abs().max():.2e} (tolerância 0,0005). Ex.: ΔLL/AT, Naïve {f4(tv[(tv.Alvo=="ΔLL/AT")&(tv.Modelo=="Naïve")].MAE_pool_recalculado.iloc[0])} e Random Forest {f4(tv[(tv.Alvo=="ΔLL/AT")&(tv.Modelo=="Random Forest")].MAE_pool_recalculado.iloc[0])}.',
     f'- **Média histórica setorial (Passo 3):** a variável dependente do treino não consta das previsões; o painel foi reconstruído do Excel com a mesma lógica do `pipeline_v10.py` (somente dados). Validação: a reconstrução reproduz exatamente as colunas `y` e `MediaHist` das previsões (diferença máxima {va[["max_abs_dif_y","max_abs_dif_MediaHist"]].max().max():.1e}; {int(va["n_sem_correspondencia"].sum())} previsões sem correspondência).',
     '- **Setor:** variável "Setor Economatica" (a mesma da v10). Observação: "Outros" é um setor da própria classificação Economatica; "Outros setores" é o agrupamento dos setores com menos de 60 previsões.',
     f'- **Tempo de execução do script:** {elapsed:.1f} s\n',
     '## Setores agrupados em "Outros setores" (menos de 60 previsões no alvo)\n']
L.append(tab(['Alvo', 'Setor agrupado', 'n previsões'], [(r.Alvo, r.Setor_agrupado, r.n_previsoes) for r in ag.itertuples()]) if len(ag) else 'Nenhum.\n')
for nome in ALVOS.values():
    S = st[st['Alvo'] == nome]; Tn = te[te['Alvo'] == nome]
    L.append(f'## {nome} — MAE e ganho sobre o Naïve por setor (Passo 2)\n')
    L.append('Ganho = 1 − MAE_modelo / MAE_Naïve.\n')
    L.append(tab(['Setor', 'n prev.', 'n emp.', 'Naïve', 'Média hist.', 'OLS', 'RF', 'XGB', 'LGBM', 'Ganho Média hist.', 'Ganho OLS', 'Ganho RF', 'Ganho XGB', 'Ganho LGBM'],
                 [(r.Setor, r.n_previsoes, r.n_empresas, f4(r.MAE_Naive), f4(r.MAE_MediaHist), f4(r.MAE_OLS), f4(r.MAE_RandomForest), f4(r.MAE_XGBoost), f4(r.MAE_LightGBM),
                   f1(r.Ganho_MediaHist_pct), f1(r.Ganho_OLS_pct), f1(r.Ganho_RandomForest_pct), f1(r.Ganho_XGBoost_pct), f1(r.Ganho_LightGBM_pct)) for r in S.itertuples()]))
    L.append(f'### {nome} — teste de diferença de perdas (perda absoluta) contra o Naïve, por setor\n')
    L.append('Diferença média = MAE do modelo − MAE do Naïve, por observação (negativo = modelo melhor); EP clusterizados por empresa; p-valor entre parênteses.\n')
    rows = []
    for s in S['Setor']:
        cell = []
        for m in MOD[1:]:
            x = Tn[(Tn['Setor'] == s) & (Tn['Modelo'] == NOME[m])].iloc[0]
            cell.append('n insuficiente' if x['Status'] != 'testado' else f'{x["Dif_media"]:+.4f} ({fp(x["p_valor"])})'.replace('.', ',', 1))
        rows.append([s] + cell)
    L.append(tab(['Setor', 'Média hist.', 'OLS', 'RF', 'XGB', 'LGBM'], rows))
L.append('## Controle setorial no benchmark — média histórica setorial × Random Forest (Passo 3)\n')
L.append('Média histórica setorial = média da variável dependente (winsorizada com os limites do treino) no mesmo setor, nos anos de treino da rodada; setor sem histórico → média do treino.\n')
L.append(tab(['Alvo', 'Setor', 'n prev.', 'MAE Naïve', 'MAE Média setorial', 'Ganho Média setorial', 'MAE RF', 'Ganho RF'],
             [(r.Alvo, r.Setor, r.n_previsoes, f4(r.MAE_Naive), f4(r.MAE_MediaSetorial), f1(r.Ganho_MediaSetorial_pct), f4(r.MAE_RandomForest), f1(r.Ganho_RandomForest_pct)) for r in bb.itertuples()]))
L.append('## Resumo agregado (Passo 4)\n')
L.append('"Supera" = MAE do modelo menor que o do Naïve no setor. "Significativo" = diferença média negativa com p < 0,05 (perda absoluta, EP clusterizados), entre os setores com pelo menos 10 empresas.\n')
L.append(tab(['Alvo', 'Modelo', 'Setores (grupos)', 'Supera o Naïve', 'Setores testados', 'Supera e significativo a 5%', 'Pior e significativo a 5%'],
             [(r.Alvo, r.Modelo, r.n_setores, r.setores_supera_Naive, r.setores_testados, r.supera_e_significativo_5pct, r.pior_e_significativo_5pct) for r in rs.itertuples()]))
m0 = mu.iloc[0]
L.append(f'**Comparações múltiplas:** foram realizados {int(m0.testes_realizados_total)} testes (5 modelos × setores com ≥ 10 empresas × 3 alvos), dos quais {int(m0.testes_realizados_RF_XGB_LGBM)} com RF, XGBoost e LightGBM; {int(m0.testes_nao_realizados_n_insuficiente)} combinações não foram testadas por n insuficiente. Sob a hipótese nula em todos os testes, seriam esperados cerca de {str(round(m0.falsos_positivos_esperados_5pct_sob_H0_total, 1)).replace(".", ",")} resultados significativos a 5% apenas por acaso. Os resultados não implicam relações causais.\n')
L.append('## Limitações\n')
L += ['- **Setores pequenos:** vários setores têm poucas previsões e poucas empresas; as métricas setoriais são instáveis e setores com menos de 60 previsões foram agrupados, o que mistura setores heterogêneos em "Outros setores".',
      '- **Comparações múltiplas:** o número de testes (acima) eleva a probabilidade de resultados significativos por acaso.',
      '- **Sem correção para multiplicidade:** os p-valores reportados são nominais; não foi aplicada correção (Bonferroni, Holm ou FDR).',
      '- **Natureza descritiva:** os resultados descrevem diferenças de erro de previsão entre setores; não identificam causas nem efeitos do setor sobre o desempenho.',
      '- **Hiperparâmetros e previsões herdados da v10:** os modelos foram otimizados para a amostra completa, e não por setor; as previsões não foram reestimadas.',
      '- **Testes dentro do setor:** com poucas empresas, os erros-padrão clusterizados por empresa são imprecisos; por isso setores com menos de 10 empresas não foram testados.']
open(os.path.join(OUT, 'RESULTADOS_SETOR.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print(f'FIM em {elapsed:.1f} s')
