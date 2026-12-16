# -*- coding: utf-8 -*-
"""Inferencia robusta a dependencia entre empresas no mesmo ano para os testes de diferenca de perdas da v10.

Uso: python src/v10/analise_inferencia.py <raiz_do_projeto>

Entradas: somente resultados_v10/tabelas/previsoes_<alvo>.csv (e testes_perdas.csv para a trava de replicacao);
resultados_v10_y_bruto/ e usado apenas se contiver y bruto por observacao (colunas firm, Ano, y_bruto).
Nao retreina modelos, nao gera graficos. Grava apenas em resultados_v10_inferencia/.
"""
import glob, os, sys, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
T0 = time.time()
ROOT = sys.argv[1]
SRC = os.path.join(ROOT, 'resultados_v10', 'tabelas')
OUT = os.path.join(ROOT, 'resultados_v10_inferencia'); os.makedirs(OUT, exist_ok=True)
ALVOS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
NOME = {'Naive': 'Naïve', 'MediaHist': 'Média histórica', 'OLS': 'OLS', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM'}
ML = ['RandomForest', 'XGBoost', 'LightGBM']
MODELOS_TESTE = ['OLS'] + ML
MOD_ANO = ['Naive', 'MediaHist', 'OLS'] + ML
PERDAS = {'absoluta': np.abs, 'quadratica': lambda e: e ** 2}
B, SEED, ALPHA = 5000, 42, 0.05
P = {t: pd.read_csv(os.path.join(SRC, f'previsoes_{t}.csv')) for t in ALVOS}

def perdas(p, m, ref, perda, ycol='y'):
    f = PERDAS[perda]
    return (f(p[ycol] - p[m]) - f(p[ycol] - p[ref])).values

def m_a(d, firm):          # (a) cluster por empresa (como na v10: normal assintotica)
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(firm)[0]})
    return float(r.params[0]), float(r.bse[0]), float(r.pvalues[0])

def m_b(d, ano, gl=8):     # (b) cluster por ano, t com 8 g.l.
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(ano)[0]})
    tt = r.params[0] / r.bse[0]
    return float(r.bse[0]), float(2 * stats.t.sf(abs(tt), gl))

def m_c(d, firm, ano, gl=8):   # (c) dois sentidos (CGM: V_emp + V_ano - V_emp*ano), t com G-1 = 8 g.l.
    g2 = np.column_stack([pd.factorize(firm)[0], pd.factorize(ano)[0]])
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': g2})
    se = float(r.bse[0])
    if not np.isfinite(se) or se <= 0: return np.nan, np.nan
    return se, float(2 * stats.t.sf(abs(r.params[0] / se), gl))

def m_d(d, ano):           # (d) teste t sobre as 9 medias anuais
    med = pd.Series(d).groupby(np.asarray(ano)).mean()
    tt, pv = stats.ttest_1samp(med.values, 0.0)
    return len(med), float(pv)

def m_e(d, ano, rng):      # (e) bootstrap por blocos de ano (media empilhada recentrada)
    s = pd.DataFrame({'d': d, 'a': np.asarray(ano)}).groupby('a')['d'].agg(['sum', 'count'])
    sums, cnts = s['sum'].values, s['count'].values; G = len(s)
    dbar = sums.sum() / cnts.sum()
    idx = rng.integers(0, G, size=(B, G))
    mstar = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.mean(np.abs(mstar - dbar) >= abs(dbar)))

# ---------------------------------------------------------------- Trava 1: replicacao da Tabela 4
ref_v10 = pd.read_csv(os.path.join(SRC, 'testes_perdas.csv'))
trava = []
for t, nome in ALVOS.items():
    for ref in ['Naive', 'OLS']:
        for m in ML:
            for perda in PERDAS:
                dmed, se, pv = m_a(perdas(P[t], m, ref, perda), P[t]['firm'])
                v = ref_v10[(ref_v10.Alvo == nome) & (ref_v10.Referencia == ref) & (ref_v10.Modelo == m) & (ref_v10.Perda == perda)]
                if len(v) != 1:
                    print(f'TRAVA 1 FALHOU: linha da Tabela 4 nao encontrada ({nome}, {ref}, {m}, {perda})'); sys.exit(1)
                v = v.iloc[0]
                trava.append(dict(Alvo=nome, Referencia=NOME[ref], Modelo=NOME[m], Perda=perda, Dif_media=dmed, Dif_media_v10=v.Dif_media,
                                  p=pv, p_v10=v.p_valor, OK=(abs(dmed - v.Dif_media) <= 1e-6) and (round(pv, 3) == round(v.p_valor, 3))))
trava = pd.DataFrame(trava); trava.to_csv(os.path.join(OUT, 'trava1_replicacao_tabela4.csv'), index=False)
if not trava['OK'].all():
    print('TRAVA 1 FALHOU:'); print(trava[~trava.OK][['Alvo', 'Referencia', 'Modelo', 'Perda', 'Dif_media', 'Dif_media_v10', 'p', 'p_v10']].to_string(index=False)); sys.exit(1)

# ---------------------------------------------------------------- Passo 3: cinco metodos
rng = np.random.default_rng(SEED)
rows = []
for t, nome in ALVOS.items():
    p = P[t]
    for ref in ['Naive', 'OLS']:
        for m in MODELOS_TESTE:
            if m == ref: continue
            for perda in PERDAS:
                d = perdas(p, m, ref, perda)
                dmed, se_a, pa = m_a(d, p['firm'])
                se_b, pb = m_b(d, p['AnoPrevisto'])
                se_c, pc = m_c(d, p['firm'], p['AnoPrevisto'])
                nanos, pd_ = m_d(d, p['AnoPrevisto'])
                pe = m_e(d, p['AnoPrevisto'], rng)
                rows.append(dict(Alvo=nome, Referencia=NOME[ref], Modelo=NOME[m], Perda=perda, n=len(d), anos=nanos, Dif_media=dmed,
                                 EP_a_empresa=se_a, EP_b_ano=se_b, EP_c_dois_sentidos=se_c,
                                 p_a_empresa=pa, p_b_ano_t8=pb, p_c_dois_sentidos_t8=pc, p_d_medias_anuais_t8=pd_, p_e_bootstrap_ano=pe))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'pvalores_cinco_metodos.csv'), index=False)

# mudancas de significancia (a) -> demais
MET = {'b': 'p_b_ano_t8', 'c': 'p_c_dois_sentidos_t8', 'd': 'p_d_medias_anuais_t8', 'e': 'p_e_bootstrap_ano'}
mud = []
for r in R.itertuples():
    sa = r.p_a_empresa < ALPHA
    for k, c in MET.items():
        pv = getattr(r, c)
        if np.isnan(pv): continue
        sk = pv < ALPHA
        if sk != sa:
            mud.append(dict(Alvo=r.Alvo, Referencia=r.Referencia, Modelo=r.Modelo, Perda=r.Perda, Metodo=k, p_a=r.p_a_empresa, p_metodo=pv,
                            Signif_a='sim' if sa else 'não', Signif_metodo='sim' if sk else 'não'))
mud = pd.DataFrame(mud, columns=['Alvo', 'Referencia', 'Modelo', 'Perda', 'Metodo', 'p_a', 'p_metodo', 'Signif_a', 'Signif_metodo'])
mud.to_csv(os.path.join(OUT, 'mudancas_significancia.csv'), index=False)

# ---------------------------------------------------------------- Passo 4: multiplicidade (36 testes)
M36 = R[R.Modelo.isin([NOME[m] for m in ML])].copy()
assert len(M36) == 36, len(M36)
for k in ['d', 'e']:
    c = MET[k]
    M36[f'p_{k}_Holm'] = multipletests(M36[c].values, alpha=ALPHA, method='holm')[1]
    M36[f'p_{k}_BH'] = multipletests(M36[c].values, alpha=ALPHA, method='fdr_bh')[1]
M36 = M36[['Alvo', 'Referencia', 'Modelo', 'Perda', 'Dif_media', 'p_d_medias_anuais_t8', 'p_d_Holm', 'p_d_BH', 'p_e_bootstrap_ano', 'p_e_Holm', 'p_e_BH']]
M36.to_csv(os.path.join(OUT, 'pvalores_ajustados_36.csv'), index=False)

# ---------------------------------------------------------------- Passo 5: tabela por ano
ano_rows, cont_rows = [], []
for t, nome in ALVOS.items():
    p = P[t]
    mae = {m: p.groupby('AnoPrevisto').apply(lambda g: np.mean(np.abs(g['y'] - g[m]))) for m in MOD_ANO}
    for m in MOD_ANO:
        row = dict(Alvo=nome, Modelo=NOME[m]); row.update({str(a): float(v) for a, v in mae[m].items()})
        row['Anos_MAE_menor_que_Naive'] = int((mae[m] < mae['Naive']).sum()) if m != 'Naive' else np.nan
        row['Anos_RF_menor_que_modelo'] = int((mae['RandomForest'] < mae[m]).sum()) if m != 'RandomForest' else np.nan
        ano_rows.append(row)
pd.DataFrame(ano_rows).to_csv(os.path.join(OUT, 'mae_por_ano.csv'), index=False)

# ---------------------------------------------------------------- Passo 6: y bruto (somente se houver y bruto por observacao)
ybr_dir = os.path.join(ROOT, 'resultados_v10_y_bruto'); ybr_status = 'pasta inexistente'
ybr_rows = []
if os.path.isdir(ybr_dir):
    cand = [f for f in glob.glob(os.path.join(ybr_dir, '*.csv')) if {'firm', 'Ano', 'y_bruto'}.issubset(pd.read_csv(f, nrows=0).columns)]
    if not cand:
        ybr_status = ('pasta existe, mas não contém y bruto por observação (apenas tabelas agregadas: ' +
                      ', '.join(sorted(os.path.basename(f) for f in glob.glob(os.path.join(ybr_dir, '*.csv')))) + '); passo não executado')
    else:
        Y = pd.read_csv(cand[0])
        for t, nome in ALVOS.items():
            q = P[t].merge(Y[Y.get('Alvo', nome) == nome][['firm', 'Ano', 'y_bruto']] if 'Alvo' in Y else Y[['firm', 'Ano', 'y_bruto']], on=['firm', 'Ano'], how='left')
            for perda in PERDAS:
                d = perdas(q, 'RandomForest', 'Naive', perda, ycol='y_bruto')
                se_b, pb = m_b(d, q['AnoPrevisto']); _, pd_ = m_d(d, q['AnoPrevisto'])
                ybr_rows.append(dict(Alvo=nome, Perda=perda, Dif_media=float(np.mean(d)), p_b_ano_t8=pb, p_d_medias_anuais_t8=pd_))
        ybr_status = f'executado com {os.path.basename(cand[0])}'
        pd.DataFrame(ybr_rows).to_csv(os.path.join(OUT, 'rf_vs_naive_y_bruto.csv'), index=False)
pd.DataFrame([dict(status=ybr_status)]).to_csv(os.path.join(OUT, 'status_y_bruto.csv'), index=False)
elapsed = time.time() - T0

# ---------------------------------------------------------------- Relatorio (a partir dos CSVs)
rd = lambda f: pd.read_csv(os.path.join(OUT, f))
pv = lambda x: '–' if pd.isna(x) else ('<0,001' if x < 0.001 else f'{x:.3f}'.replace('.', ','))
fd = lambda x: f'{x:+.5f}'.replace('.', ',')
tab = lambda h, rows: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows) + '\n'
tv, pr, mu, aj, an, st = rd('trava1_replicacao_tabela4.csv'), rd('pvalores_cinco_metodos.csv'), rd('mudancas_significancia.csv'), rd('pvalores_ajustados_36.csv'), rd('mae_por_ano.csv'), rd('status_y_bruto.csv')
anos = [c for c in an.columns if c.isdigit()]
L = ['# Inferência robusta à dependência entre empresas no mesmo ano — testes de diferença de perdas (v10)\n',
     f'Data: {time.strftime("%d/%m/%Y %H:%M")}. Fonte: `resultados_v10/tabelas/previsoes_<alvo>.csv` (nenhum modelo retreinado). Diferença de perdas por observação: d = L(modelo) − L(referência); negativo = modelo melhor. Avaliação contra o y da v10 (winsorizado com os limites do treino).\n',
     f'**Trava 1 (replicação da Tabela 4):** {"APROVADA" if tv.OK.all() else "REPROVADA"} — {len(tv)} comparações (RF, XGBoost, LightGBM × Naïve/OLS × 2 perdas × 3 alvos); diferença máxima da média {tv.eval("abs(Dif_media - Dif_media_v10)").max():.1e} (tolerância 1e-6); p-valores idênticos em 3 casas decimais.\n',
     '**Métodos:** (a) EP clusterizado por empresa, normal (v10); (b) EP clusterizado por ano (9 grupos), t com 8 g.l.; (c) EP em dois sentidos empresa × ano (Cameron–Gelbach–Miller), t com 8 g.l.; (d) teste t sobre as 9 médias anuais de d (8 g.l.); (e) bootstrap por blocos de ano (5.000 réplicas, semente 42, média empilhada recentrada, bilateral).\n',
     '## (i) P-valores pelos cinco métodos\n',
     tab(['Alvo', 'Referência', 'Modelo', 'Perda', 'Dif. média', '(a) empresa', '(b) ano', '(c) dois sentidos', '(d) médias anuais', '(e) bootstrap ano'],
         [(r.Alvo, r.Referencia, r.Modelo, r.Perda, fd(r.Dif_media), pv(r.p_a_empresa), pv(r.p_b_ano_t8), pv(r.p_c_dois_sentidos_t8), pv(r.p_d_medias_anuais_t8), pv(r.p_e_bootstrap_ano)) for r in pr.itertuples()]),
     '## (ii) Comparações cuja conclusão a 5% muda entre o método (a) e os demais\n']
cnt = mu.groupby('Metodo').size().reindex(['b', 'c', 'd', 'e']).fillna(0).astype(int)
L.append(f'Total de comparações: {len(pr)}. Mudanças em relação a (a): (b) {cnt["b"]}; (c) {cnt["c"]}; (d) {cnt["d"]}; (e) {cnt["e"]}.\n')
L.append(tab(['Alvo', 'Referência', 'Modelo', 'Perda', 'Método', 'p (a)', 'p (método)', 'Signif. (a)', 'Signif. (método)'],
             [(r.Alvo, r.Referencia, r.Modelo, r.Perda, r.Metodo, pv(r.p_a), pv(r.p_metodo), r.Signif_a, r.Signif_metodo) for r in mu.itertuples()]) if len(mu) else 'Nenhuma.\n')
L.append('## (iii) P-valores ajustados para multiplicidade (36 testes: RF, XGBoost, LightGBM × Naïve/OLS × 2 perdas × 3 alvos)\n')
L.append(tab(['Alvo', 'Referência', 'Modelo', 'Perda', '(d) bruto', '(d) Holm', '(d) BH', '(e) bruto', '(e) Holm', '(e) BH'],
             [(r.Alvo, r.Referencia, r.Modelo, r.Perda, pv(r.p_d_medias_anuais_t8), pv(r.p_d_Holm), pv(r.p_d_BH), pv(r.p_e_bootstrap_ano), pv(r.p_e_Holm), pv(r.p_e_BH)) for r in aj.itertuples()]))
L.append(f'Número de testes com p ajustado < 0,05: (d) Holm {int((aj.p_d_Holm < ALPHA).sum())}, (d) BH {int((aj.p_d_BH < ALPHA).sum())}; (e) Holm {int((aj.p_e_Holm < ALPHA).sum())}, (e) BH {int((aj.p_e_BH < ALPHA).sum())}.\n')
L.append('## (iv) MAE por ano previsto e contagem de sinais\n')
L.append('"Anos < Naïve" = número dos 9 anos em que o MAE do modelo é menor que o do Naïve; "Anos RF < modelo" = número dos 9 anos em que o MAE do RF é menor que o do modelo da linha.\n')
f4 = lambda x: '–' if pd.isna(x) else f'{x:.4f}'.replace('.', ',')
fi = lambda x: '–' if pd.isna(x) else str(int(x))
L.append(tab(['Alvo', 'Modelo'] + anos + ['Anos < Naïve', 'Anos RF < modelo'],
             [[r['Alvo'], r['Modelo']] + [f4(r[a]) for a in anos] + [fi(r['Anos_MAE_menor_que_Naive']), fi(r['Anos_RF_menor_que_modelo'])] for _, r in an.iterrows()]))
L.append('## Testes com y bruto (RF vs. Naïve, métodos b e d)\n')
L.append(f'Status: {st.status.iloc[0]}.\n')
if os.path.exists(os.path.join(OUT, 'rf_vs_naive_y_bruto.csv')):
    yb = rd('rf_vs_naive_y_bruto.csv')
    L.append(tab(['Alvo', 'Perda', 'Dif. média', '(b) ano', '(d) médias anuais'], [(r.Alvo, r.Perda, fd(r.Dif_media), pv(r.p_b_ano_t8), pv(r.p_d_medias_anuais_t8)) for r in yb.itertuples()]))
L.append(f'Tempo de execução: {elapsed:.1f} s.\n')
open(os.path.join(OUT, 'RESULTADOS_INFERENCIA.md'), 'w', encoding='utf-8').write('\n'.join(L))

# ---------------------------------------------------------------- console minimo
print('Trava 1: APROVADA')
c = mu[mu.Metodo.isin(['b', 'd', 'e'])].groupby(['Alvo', 'Metodo']).size().unstack(fill_value=0).reindex(index=list(ALVOS.values()), columns=['b', 'd', 'e'], fill_value=0)
print(f'Mudancas de significancia a 5% em relacao ao metodo (a) (de {len(pr) // 3} comparacoes por alvo):')
print(c.to_string())
