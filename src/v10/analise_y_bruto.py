# -*- coding: utf-8 -*-
"""Avaliacao das previsoes da v10 contra a variavel dependente BRUTA (sem winsorizacao).

Uso: python src/v10/analise_y_bruto.py <raiz_do_projeto>

- Nao retreina modelos: usa resultados_v10/tabelas/previsoes_<alvo>.csv.
- pipeline_v10.py nao tem guarda `if __name__ == "__main__"` (importa-lo executaria o pipeline inteiro).
  Por isso as funcoes `ano_da_coluna`, `limites_winsor` e `aplica_winsor` sao carregadas do proprio arquivo
  via `ast` (somente as definicoes das funcoes sao executadas), sem modifica-lo.
- A reconstrucao do painel segue a de analise_setor.py (mesma logica de dados do pipeline_v10.py).
- Grava apenas em resultados_v10_y_bruto/. Sem graficos.
"""
import ast, os, sys, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings('ignore')
T0 = time.time()
ROOT = sys.argv[1]
SRC = os.path.join(ROOT, 'resultados_v10', 'tabelas')
OUT = os.path.join(ROOT, 'resultados_v10_y_bruto'); os.makedirs(OUT, exist_ok=True)
ALVOS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
MOD = ['Naive', 'MediaHist', 'OLS', 'RandomForest', 'XGBoost', 'LightGBM']
NOME = {'Naive': 'Naïve', 'MediaHist': 'Média histórica', 'OLS': 'OLS', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM'}
TOL1, TOL2, AT_MIN = 1e-9, 5e-4, 10_000

def parar(msg):
    print(msg); sys.exit(1)

# ---------------------------------------------------------------- funcoes do pipeline_v10.py (via ast, sem modificar)
src_pipe = open(os.path.join(ROOT, 'src', 'v10', 'pipeline_v10.py'), encoding='utf-8').read()
tree = ast.parse(src_pipe)
FUNCS = ['ano_da_coluna', 'limites_winsor', 'aplica_winsor']
ns = {'np': np, 'pd': pd, 're': __import__('re')}
mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS], type_ignores=[])
exec(compile(mod, 'pipeline_v10.py', 'exec'), ns)
if not all(f in ns for f in FUNCS): parar('Funcoes do pipeline nao encontradas')
ano_da_coluna, limites_winsor, aplica_winsor = ns['ano_da_coluna'], ns['limites_winsor'], ns['aplica_winsor']

# ---------------------------------------------------------------- painel (mesma reconstrucao de analise_setor.py)
VARMAP = {'Ativo Tot': 'AT', 'Lucro Liquido': 'LL', 'EBITDA': 'EBITDA', 'FCL': 'FCL'}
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

# ---------------------------------------------------------------- y bruto + trava 1
P, trava1 = {}, []
for t, nome in ALVOS.items():
    p = pd.read_csv(os.path.join(SRC, f'previsoes_{t}.csv'))
    df = NF[NF[t].notna()]
    rec = []
    for T in sorted(p['Ano'].unique()):
        tr = df[df['Ano'] < T]; te = df[df['Ano'] == T]
        lim = limites_winsor(tr, [t], (0.01, 0.99))           # funcao do pipeline (min_grupo=30 por padrao)
        tw = aplica_winsor(te[['Setor', t]], lim)
        rec.append(pd.DataFrame({'firm': te['firm'].values, 'Ano': T, 'y_bruto': te[t].values, 'y_rewinsor': tw[t].values}))
    R = pd.concat(rec)
    n0 = len(p); p = p.merge(R, on=['firm', 'Ano'], how='left')
    if len(p) != n0: parar(f'TRAVA 1 FALHOU ({nome}): chave firm+Ano duplicada')
    sem = int(p['y_bruto'].isna().sum()); dif = float((p['y'] - p['y_rewinsor']).abs().max())
    trava1.append(dict(Alvo=nome, n_previsoes=n0, chaves_sem_correspondencia=sem, dif_max_y_rewinsorizado=dif, OK=(sem == 0 and dif <= TOL1)))
    P[t] = p
trava1 = pd.DataFrame(trava1); trava1.to_csv(os.path.join(OUT, 'trava1_winsorizacao.csv'), index=False)
if not trava1['OK'].all(): parar('TRAVA 1 FALHOU:\n' + trava1.to_string(index=False))

# ---------------------------------------------------------------- trava 2
trava2 = []
for t, nome in ALVOS.items():
    ref = pd.read_csv(os.path.join(SRC, f'metricas_{t}.csv'), index_col=0)
    for m in MOD:
        mae = float(np.mean(np.abs(P[t]['y'] - P[t][m])))
        trava2.append(dict(Alvo=nome, Modelo=NOME[m], MAE_y_winsorizado=mae, MAE_pool_v10=float(ref.loc[m, 'MAE_pool']), Diferenca=mae - float(ref.loc[m, 'MAE_pool'])))
trava2 = pd.DataFrame(trava2); trava2['OK'] = trava2['Diferenca'].abs() <= TOL2
trava2.to_csv(os.path.join(OUT, 'trava2_mae_v10.csv'), index=False)
if not trava2['OK'].all(): parar('TRAVA 2 FALHOU:\n' + trava2[~trava2['OK']].to_string(index=False))

# ---------------------------------------------------------------- passo 5: metricas com y bruto
met = []
for t, nome in ALVOS.items():
    y = P[t]['y_bruto']; mae_n = np.mean(np.abs(y - P[t]['Naive'])); rmse_n = np.sqrt(np.mean((y - P[t]['Naive']) ** 2))
    for m in MOD:
        e = y - P[t][m]; mae = float(np.mean(np.abs(e))); rmse = float(np.sqrt(np.mean(e ** 2)))
        met.append(dict(Alvo=nome, Modelo=NOME[m], n=len(e), MAE=mae, RMSE=rmse, Ganho_MAE_vs_Naive_pct=100 * (1 - mae / mae_n), Ganho_RMSE_vs_Naive_pct=100 * (1 - rmse / rmse_n)))
met = pd.DataFrame(met); met.to_csv(os.path.join(OUT, 'metricas_y_bruto.csv'), index=False)

# ---------------------------------------------------------------- passo 6: testes de perdas com y bruto
tes = []
for t, nome in ALVOS.items():
    p = P[t]; grp = pd.factorize(p['firm'])[0]
    for ref in ['Naive', 'OLS']:
        for m in MOD:
            if m == ref: continue
            for perda, f in [('absoluta', np.abs), ('quadratica', lambda e: e ** 2)]:
                d = f(p['y_bruto'] - p[m]) - f(p['y_bruto'] - p[ref])
                r = sm.OLS(d.values, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': grp})
                tes.append(dict(Alvo=nome, Referencia=NOME[ref], Modelo=NOME[m], Perda=perda, Dif_media=float(r.params[0]), t=float(r.tvalues[0]), p_valor=float(r.pvalues[0])))
tes = pd.DataFrame(tes); tes.to_csv(os.path.join(OUT, 'testes_perdas_y_bruto.csv'), index=False)

# ---------------------------------------------------------------- passo 7: diagnostico
dia = []
for t, nome in ALVOS.items():
    p = P[t]; alt = (p['y'] - p['y_bruto']).abs() > 1e-12
    row = dict(Alvo=nome, n_previsoes=len(p), n_alteradas=int(alt.sum()), pct_alteradas=100 * alt.mean())
    for lbl, mask in [('alteradas', alt), ('nao_alteradas', ~alt)]:
        q = p[mask]
        mn = float(np.mean(np.abs(q['y_bruto'] - q['Naive']))) if len(q) else np.nan
        mr = float(np.mean(np.abs(q['y_bruto'] - q['RandomForest']))) if len(q) else np.nan
        row.update({f'n_{lbl}': int(mask.sum()), f'MAE_Naive_{lbl}': mn, f'MAE_RF_{lbl}': mr, f'Ganho_RF_{lbl}_pct': 100 * (1 - mr / mn) if len(q) else np.nan})
    dia.append(row)
dia = pd.DataFrame(dia); dia.to_csv(os.path.join(OUT, 'diagnostico_winsorizacao.csv'), index=False)
elapsed = time.time() - T0

# ---------------------------------------------------------------- relatorio (a partir dos CSVs)
rd = lambda f: pd.read_csv(os.path.join(OUT, f))
c = lambda x, d=4: '–' if pd.isna(x) else f'{x:.{d}f}'.replace('.', ',')
pc = lambda x: '–' if pd.isna(x) else f'{x:.1f}%'.replace('.', ',')
pv = lambda x: '<0,001' if x < 0.001 else f'{x:.3f}'.replace('.', ',')
tab = lambda h, rows: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows) + '\n'
t1, t2, mt, ts, dg = rd('trava1_winsorizacao.csv'), rd('trava2_mae_v10.csv'), rd('metricas_y_bruto.csv'), rd('testes_perdas_y_bruto.csv'), rd('diagnostico_winsorizacao.csv')
L = ['# Avaliação das previsões da v10 contra a variável dependente bruta\n',
     f'Data: {time.strftime("%d/%m/%Y %H:%M")}. **A avaliação usa o y bruto (sem winsorização)**; as previsões são as mesmas de `resultados_v10/tabelas/previsoes_<alvo>.csv` (nenhum modelo foi retreinado).\n',
     '## Travas\n',
     f'- **Trava 1** (winsorização do pipeline aplicada ao y bruto reproduz a coluna `y`): {"APROVADA" if t1.OK.all() else "REPROVADA"} — diferença máxima {t1.dif_max_y_rewinsorizado.max():.1e} (tolerância 1e-9); chaves sem correspondência: {int(t1.chaves_sem_correspondencia.sum())}.',
     f'- **Trava 2** (MAE contra y winsorizado reproduz `metricas_<alvo>.csv`, pooled): {"APROVADA" if t2.OK.all() else "REPROVADA"} — diferença máxima {t2.Diferenca.abs().max():.1e} (tolerância 5e-4).\n',
     '## Métricas empilhadas com y bruto (passo 5)\n',
     tab(['Alvo', 'Modelo', 'n', 'MAE', 'RMSE', 'Ganho de MAE vs. Naïve', 'Ganho de RMSE vs. Naïve'],
         [(r.Alvo, r.Modelo, r.n, c(r.MAE), c(r.RMSE), pc(r.Ganho_MAE_vs_Naive_pct), pc(r.Ganho_RMSE_vs_Naive_pct)) for r in mt.itertuples()]),
     '## Testes de diferença de perdas com y bruto (passo 6)\n',
     'Diferença média da perda por observação (modelo − referência; negativo = modelo melhor), OLS na constante, EP clusterizados por empresa; p-valor entre parênteses.\n']
rows = []
for (a, ref, m), gq in ts.groupby(['Alvo', 'Referencia', 'Modelo'], sort=False):
    ab = gq[gq.Perda == 'absoluta'].iloc[0]; qd = gq[gq.Perda == 'quadratica'].iloc[0]
    rows.append((a, ref, m, f'{ab.Dif_media:+.5f} ({pv(ab.p_valor)})'.replace('.', ',', 1), f'{qd.Dif_media:+.5f} ({pv(qd.p_valor)})'.replace('.', ',', 1)))
L.append(tab(['Alvo', 'Referência', 'Modelo', 'Perda absoluta', 'Perda quadrática'], rows))
L.append('## Diagnóstico: observações alteradas pela winsorização (passo 7)\n')
L.append(tab(['Alvo', 'n previsões', 'Alteradas (n)', 'Alteradas (%)', 'MAE Naïve (alteradas)', 'MAE RF (alteradas)', 'Ganho RF (alteradas)', 'MAE Naïve (não alteradas)', 'MAE RF (não alteradas)', 'Ganho RF (não alteradas)'],
             [(r.Alvo, r.n_previsoes, r.n_alteradas, pc(r.pct_alteradas), c(r.MAE_Naive_alteradas), c(r.MAE_RF_alteradas), pc(r.Ganho_RF_alteradas_pct),
               c(r.MAE_Naive_nao_alteradas), c(r.MAE_RF_nao_alteradas), pc(r.Ganho_RF_nao_alteradas_pct)) for r in dg.itertuples()]))
L.append(f'Tempo de execução: {elapsed:.1f} s.\n')
open(os.path.join(OUT, 'RESULTADOS_Y_BRUTO.md'), 'w', encoding='utf-8').write('\n'.join(L))

# ---------------------------------------------------------------- console: so o resumo final
print(f'Trava 1: APROVADA (dif. max. {trava1.dif_max_y_rewinsorizado.max():.1e}; chaves sem correspondencia: {int(trava1.chaves_sem_correspondencia.sum())})')
print(f'Trava 2: APROVADA (dif. max. {trava2.Diferenca.abs().max():.1e})')
print('Ganho de MAE sobre o Naive (%) - avaliacao com y bruto:')
print(met.pivot(index='Alvo', columns='Modelo', values='Ganho_MAE_vs_Naive_pct').reindex(index=list(ALVOS.values()), columns=[NOME[m] for m in MOD]).round(1).to_string())
