# -*- coding: utf-8 -*-
"""Robustez 2 — respostas ao plano de correções pré-defesa (Ítalo Cruz).

Uso (na raiz do repositório):
    python src/v10/robustez2.py .

O que faz (nada é sobrescrito; tudo vai para resultados_v10_robustez2/):
  0. Confere se os arquivos necessários existem e carrega os hiperparâmetros do Optuna
     (resultados_v10/tabelas/hiperparametros.json). NÃO roda o Optuna.
  1. Trava: retreina a rodada 2016 de ΔLL/AT e compara com previsoes_Y_LL.csv.
  2. Variantes (9 rodadas × 3 alvos, mesmos hiperparâmetros):
       V0 original reajustado (referência)        V1 perda absoluta (OB-03)
       V3 sem indicadoras de segmento (OB-05)     V4 com indicador PL<=0 (OB-07)
       V5 sem Accruals/AT (FR-03)
  3. SHAP do Random Forest (V0 e V5) (FR-03).
  4. Painel: teste de igualdade CFO/AT = Accruals/AT, perda de observações (OB-06);
     n por cenário da Tabela 10 (FR-02); contagem de PL<=0 (OB-07).
  5. Relatório RESULTADOS_ROBUSTEZ2.md + CSVs.
"""
import os, sys, json, time, glob, warnings
try:
    import numpy as np
except ModuleNotFoundError:
    sys.exit('\n*** PAROU: este Python (' + sys.executable + ') não tem as bibliotecas do projeto. '
             'Rode com o Python do ambiente virtual do projeto (ver instruções do Claude).')
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
T0 = time.time()
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTR = os.path.join(ROOT, 'resultados_v10_robustez2'); FIGR = os.path.join(OUTR, 'figuras')
os.makedirs(FIGR, exist_ok=True)
TABV10 = os.path.join(ROOT, 'resultados_v10', 'tabelas')
ALVOS = ['Y_LL', 'Y_EBITDA', 'Y_FCL']
NOME = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
ML = ['RandomForest', 'XGBoost', 'LightGBM']


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def pare(msg):
    print('\n*** PAROU: ' + msg, flush=True)
    sys.exit(1)


def acha(padrao):
    r = sorted(glob.glob(os.path.join(ROOT, padrao), recursive=True))
    return r[0] if r else None


# ------------------------------------------------------------------ 0. Arquivos
ARQ = {'pipeline': acha('src/v10/pipeline_v10.py'), 'excel': acha('economatica Atualizado.xlsx'),
       'hiper': os.path.join(TABV10, 'hiperparametros.json'),
       'painel': os.path.join(TABV10, 'ols_painel.csv'),
       'sens': os.path.join(TABV10, 'sensibilidade_outliers.csv')}
for t in ALVOS:
    ARQ[f'prev_{t}'] = os.path.join(TABV10, f'previsoes_{t}.csv')
    ARQ[f'bench_{t}'] = acha(f'resultados_v10_benchmarks/**/previsoes_bench_{t}.csv')
falta = [k for k, v in ARQ.items() if not v or not os.path.exists(v)]
if falta:
    pare('arquivos não encontrados: ' + ', '.join(falta) + '. Nada foi executado.')
log('arquivos ok')
try:  # falhar cedo, antes de gastar tempo
    import shap, statsmodels  # noqa: F401
    import xgboost as _x
    _x.XGBRegressor(objective='reg:absoluteerror', n_estimators=2).fit(np.arange(20.).reshape(-1, 1), np.arange(20.))
except Exception as e:
    pare(f'ambiente: {e!r}. Instale/atualize com: pip install -U "xgboost>=1.7" shap statsmodels')

# ------------------------------------------------------------------ 1. Pipeline blocos 1-5 (sem modelos)
src = open(ARQ['pipeline'], encoding='utf-8').read()
MARC = '# ---------------------------------------------------------------- 6. Execucao principal'
if src.count(MARC) != 1:
    pare('marcador do bloco 6 não encontrado em pipeline_v10.py')
pre = src[:src.index(MARC)]
for a, b in [("if guardar_shap and nome in ('XGBoost', 'LightGBM'):", "if guardar_shap and nome in SHAP_MODELS:"),
             ("num = [f for f in feats if f != 'Prejuizo']", "num = [f for f in feats if f not in BINARIAS]")]:
    if pre.count(a) != 1:
        pare('trecho esperado não encontrado no pipeline: ' + a)
    pre = pre.replace(a, b)
TMP = os.path.join(OUTR, '_tmp_pipeline')
sys.argv = ['pipeline_v10.py', ARQ['excel'], TMP]
ns = {'__name__': 'pipeline_v10', 'SHAP_MODELS': (), 'BINARIAS': {'Prejuizo', 'PL_neg'}}
exec(compile(pre, ARQ['pipeline'], 'exec'), ns)
NF, FEATS, rodar, xgb, lgb = ns['NF'], ns['FEATS'], ns['rodar'], ns['xgb'], ns['lgb']
RFR, SEED, build_orig, dummies_orig = ns['RandomForestRegressor'], ns['SEED'], ns['build'], ns['dummies']
NF['PL_neg'] = (NF['PL'] <= 0).astype(float).where(NF['PL'].notna())
log(f'painel reconstruído: NF={len(NF)}; {len(FEATS)} preditores')

# hiperparâmetros
H = json.load(open(ARQ['hiper'], encoding='utf-8'))
INTS = {'n_estimators', 'max_depth', 'num_leaves', 'min_child_samples', 'min_samples_leaf', 'min_samples_split'}
CACHE = {}
for t in ALVOS:
    if t not in H:
        pare(f'hiperparametros.json não tem {t}')
    for k, p in H[t].items():
        nome, T = k.rsplit('_', 1)
        CACHE.setdefault(t, {})[(nome, int(T))] = {a: (int(v) if a in INTS and v is not None else v) for a, v in p.items()}


def ler(path):
    return pd.read_csv(path, dtype={'firm': str})


ORIG = {t: ler(ARQ[f'prev_{t}']) for t in ALVOS}
BENCH = {t: ler(ARQ[f'bench_{t}'])[['firm', 'Ano', 'Q1']] for t in ALVOS}
# y bruto = alvo do painel antes da winsorização (reconstruído do Excel; não depende de arquivo)
YBR = {t: NF[['firm', 'Ano', t]].assign(firm=NF['firm'].astype(str)).rename(columns={t: 'y_bruto'}).dropna() for t in ALVOS}
NAIVE_COL = {'Y_LL': None, 'Y_EBITDA': None, 'Y_FCL': 'FCL_AT'}

# ------------------------------------------------------------------ variantes
VAR = {'v': 'V0'}


def build_v(nome, p):
    v = VAR['v']
    if v != 'V1':
        return build_orig(nome, p)
    if nome == 'XGBoost':
        return xgb.XGBRegressor(**p, objective='reg:absoluteerror', random_state=SEED, n_jobs=4)
    if nome == 'LightGBM':
        return lgb.LGBMRegressor(**p, objective='l1', subsample_freq=1, random_state=SEED, n_jobs=4, verbose=-1)
    return RFR(**p, criterion='absolute_error', random_state=SEED, n_jobs=4)


def dummies_v(tr, te):
    if VAR['v'] != 'V3':
        return dummies_orig(tr, te)
    D = pd.get_dummies(pd.concat([tr[['Setor']], te[['Setor']]], keys=['tr', 'te']).astype(str), drop_first=True, dtype=float)
    return D.loc['tr'].set_index(tr.index), D.loc['te'].set_index(te.index)


ns['build'] = build_v
ns['dummies'] = dummies_v


def roda(t, v, feats, modelos, df=None, shap_rf=False):
    VAR['v'] = v
    ns['SHAP_MODELS'] = ('RandomForest',) if shap_rf else ()
    P, _, shp = rodar(NF if df is None else df, t, feats, 'winsor_1_99', tunar=False, params_cache=CACHE[t],
                      modelos=modelos, guardar_shap=shap_rf, naive_col=NAIVE_COL[t])
    P['firm'] = P['firm'].astype(str)
    return P, shp


# ------------------------------------------------------------------ 2. Trava
P0, _ = roda('Y_LL', 'V0', FEATS, ML, df=NF[NF['Ano'] <= 2016])
O = ORIG['Y_LL']; O = O[O['Ano'] == 2016]
M = P0.merge(O, on=['firm', 'Ano'], suffixes=('', '_o'))
if len(M) != len(O) or len(M) != len(P0):
    pare(f'trava: chaves não batem (novo={len(P0)}, original={len(O)}, comuns={len(M)})')
dif = {m: float((M[m] - M[m + '_o']).abs().max()) for m in ML}
dif['y'] = float((M['y'] - M['y_o']).abs().max())
log('trava (diferença máxima, rodada 2016 de ΔLL/AT):', {k: f'{v:.2e}' for k, v in dif.items()})
if dif['y'] > 1e-9 or max(dif[m] for m in ML) > 1e-3:
    pare('trava falhou: previsões reajustadas diferem das originais. Envie esta mensagem ao Claude.')
TRAVA = 'reproduz exatamente' if max(dif.values()) <= 1e-6 else 'reproduz com diferença numérica pequena (≤ 1e-3); comparações usam V0 reajustado'

# ------------------------------------------------------------------ 3. Rodar variantes
FEATS_V5 = [f for f in FEATS if f != 'Accruals_AT']
FEATS_V4 = FEATS + ['PL_neg']
PRED, SHAP_RF = {}, {}
rf_l1_ok, rf_l1_seg = True, None
# tempo do RF com perda absoluta na primeira rodada
VAR['v'] = 'V1'
t1 = time.time()
roda('Y_LL', 'V1', FEATS, ['RandomForest'], df=NF[NF['Ano'] <= 2016])
rf_l1_seg = time.time() - t1
if rf_l1_seg > 120:
    rf_l1_ok = False
log(f'RF com perda absoluta: {rf_l1_seg:.0f}s na 1a rodada -> {"incluído" if rf_l1_ok else "PULADO (lento)"}')

for t in ALVOS:
    PRED[('V0', t)], SHAP_RF[('V0', t)] = roda(t, 'V0', FEATS, ['OLS'] + ML, shap_rf=True); log(NOME[t], 'V0 ok')
    PRED[('V1', t)], _ = roda(t, 'V1', FEATS, (ML if rf_l1_ok else ['XGBoost', 'LightGBM'])); log(NOME[t], 'V1 ok')
    PRED[('V3', t)], _ = roda(t, 'V3', FEATS, ['OLS'] + ML); log(NOME[t], 'V3 ok')
    PRED[('V4', t)], _ = roda(t, 'V4', FEATS_V4, ['OLS'] + ML); log(NOME[t], 'V4 ok')
    PRED[('V5', t)], SHAP_RF[('V5', t)] = roda(t, 'V5', FEATS_V5, ['OLS'] + ML, shap_rf=True); log(NOME[t], 'V5 ok')
for (v, t), P in PRED.items():
    P.to_csv(os.path.join(OUTR, f'previsoes_{v}_{t}.csv'), index=False)


# ------------------------------------------------------------------ 4. Avaliação
def junta(t, P):
    O = ORIG[t][['firm', 'Ano', 'y', 'Naive'] + ML]
    J = P.drop(columns=['Naive'], errors='ignore').merge(O, on=['firm', 'Ano'], suffixes=('', '_orig'))
    J = J.merge(BENCH[t], on=['firm', 'Ano']).merge(YBR[t], on=['firm', 'Ano'])
    if len(J) != len(P) or len(J) != len(ORIG[t]):
        pare(f'avaliação {t}: chaves não batem ({len(P)} x {len(ORIG[t])} -> {len(J)})')
    if (J['y'] - J['y_orig']).abs().max() > 1e-9:
        pare(f'avaliação {t}: y difere do original')
    return J


def teste(J, a, b, yc):
    out = {}
    for perda, f in [('abs', np.abs), ('quad', np.square)]:
        d = f(J[yc] - J[a]) - f(J[yc] - J[b])
        med = d.groupby(J['Ano']).mean()
        out[perda] = (float(d.mean()), float(stats.ttest_1samp(med, 0).pvalue))
    return out


V0J = {t: junta(t, PRED[('V0', t)]) for t in ALVOS}
rows = []
for (v, t), P in PRED.items():
    J = junta(t, P)
    modelos = [m for m in ['OLS'] + ML if m in P.columns]
    for yc, aval in [('y', 'winsorizado'), ('y_bruto', 'bruto')]:
        if aval == 'bruto' and v not in ('V0', 'V1'):
            continue
        mae_n = np.mean(np.abs(J[yc] - J['Naive']))
        for m in modelos:
            e = J[yc] - J[m]
            r = dict(Variante=v, Alvo=NOME[t], Avaliacao=aval, Modelo=m, n=len(J), MAE=np.mean(np.abs(e)),
                     RMSE=np.sqrt(np.mean(e ** 2)), Ganho_MAE_Naive_pct=100 * (1 - np.mean(np.abs(e)) / mae_n),
                     Ganho_MAE_Naive_rodadas_pct=100 * float((1 - e.abs().groupby(J['Ano']).mean() / (J[yc] - J['Naive']).abs().groupby(J['Ano']).mean()).mean()))
            for ref, col in [('Naive', 'Naive'), ('Q1', 'Q1')]:
                tt = teste(J, m, col, yc)
                r[f'p_abs_vs_{ref}'] = tt['abs'][1]; r[f'p_quad_vs_{ref}'] = tt['quad'][1]
            if v != 'V0':
                J2 = J.merge(V0J[t][['firm', 'Ano', m]].rename(columns={m: 'ref_v0'}), on=['firm', 'Ano'])
                tt = teste(J2, m, 'ref_v0', yc)
                r['dif_abs_vs_V0'] = tt['abs'][0]; r['p_abs_vs_V0'] = tt['abs'][1]; r['p_quad_vs_V0'] = tt['quad'][1]
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, 'metricas_variantes.csv'), index=False)

# ------------------------------------------------------------------ 5. SHAP do Random Forest
import shap
import matplotlib.pyplot as plt
shap_rows, estab = [], {}
for (v, t), lst in SHAP_RF.items():
    feats_v = FEATS_V5 if v == 'V5' else FEATS
    SV = pd.concat([x[2] for x in lst]); XV = pd.concat([x[3] for x in lst])
    cols = [c for c in feats_v if c in SV.columns]
    imp = SV[cols].abs().mean().sort_values(ascending=False)
    per = pd.DataFrame({x[1]: x[2][cols].abs().mean() for x in lst})
    rho = per.rank().corr(method='spearman').values
    estab[(v, t)] = float(np.nanmean(rho[np.triu_indices_from(rho, 1)]))
    for k, (f, val) in enumerate(imp.items(), 1):
        shap_rows.append(dict(Variante=v, Alvo=NOME[t], Posicao=k, Variavel=f, mean_abs_shap=val))
    if v == 'V0':
        plt.figure()
        shap.summary_plot(SV[cols].values, XV[cols], max_display=12, show=False)
        plt.title(f'SHAP – {NOME[t]} (Random Forest, previsões fora da amostra)', fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(FIGR, f'shap_RF_{t}.png'), dpi=200); plt.close()
S = pd.DataFrame(shap_rows); S.to_csv(os.path.join(OUTR, 'shap_random_forest.csv'), index=False)
log('SHAP RF ok')

# ------------------------------------------------------------------ 6. Painel, Tabela 10, PL<=0
import statsmodels.formula.api as smf
W = NF.copy()
for c in ns['NUM_NOT_DUMMY'] + ALVOS:
    lo, hi = W[c].quantile([.01, .99]); W[c] = W[c].clip(lo, hi)
VARS = ['ROA', 'CFO_AT', 'Accruals_AT', 'dLL_AT', 'Tamanho', 'EndivTotal', 'Prejuizo']
f2 = '{y} ~ CFO_AT + Accruals_AT + Prejuizo + dLL_AT + Tamanho + EndivTotal + C(Setor) + C(Ano)'
painel_orig = pd.read_csv(ARQ['painel'])
pr, perda = [], []
for t in ALVOS:
    base = W[W[t].notna()]
    d = W.dropna(subset=[t] + VARS)
    r = smf.ols(f2.format(y=t), data=d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d['firm'])[0]})
    w = r.t_test('CFO_AT - Accruals_AT = 0')
    po = painel_orig[(painel_orig['Alvo'] == NOME[t]) & painel_orig['Especificacao'].str.startswith('(2)') & (painel_orig['Variavel'] == 'CFO_AT')]
    conf = float(abs(po['Coef'].iloc[0] - r.params['CFO_AT'])) if len(po) else np.nan
    pr.append(dict(Alvo=NOME[t], n_painel=int(r.nobs), n_amostra_final=len(base), coef_CFO=r.params['CFO_AT'], coef_Accruals=r.params['Accruals_AT'],
                   dif=float(w.effect[0]), p_igualdade=float(w.pvalue), confere_com_ols_painel=conf))
    for vv in VARS:
        perda.append(dict(Alvo=NOME[t], Variavel=vv, faltantes=int(base[vv].isna().sum())))
PW = pd.DataFrame(pr); PW.to_csv(os.path.join(OUTR, 'painel_wald.csv'), index=False)
PF = pd.DataFrame(perda); PF.to_csv(os.path.join(OUTR, 'painel_perda_obs.csv'), index=False)
SENS = pd.read_csv(ARQ['sens'])
N10 = SENS.groupby(['Alvo', 'Cenario'])['n'].first().reset_index(); N10.to_csv(os.path.join(OUTR, 'tabela10_n.csv'), index=False)
pl = []
for t in ALVOS:
    b = NF[NF[t].notna()]
    o = ORIG[t].merge(NF[['firm', 'Ano', 'PL']].assign(firm=NF['firm'].astype(str)), on=['firm', 'Ano'], how='left')
    pl.append(dict(Alvo=NOME[t], amostra_n=len(b), PL_menor_igual_0=int((b['PL'] <= 0).sum()), pct=100 * (b['PL'] <= 0).mean(),
                   previsoes_PL_menor_igual_0=int((o['PL'] <= 0).sum()), pct_previsoes=100 * (o['PL'] <= 0).mean()))
PL = pd.DataFrame(pl); PL.to_csv(os.path.join(OUTR, 'pl_negativo.csv'), index=False)
painel_tab = painel_orig.copy(); painel_tab.to_csv(os.path.join(OUTR, 'painel_coef_ep.csv'), index=False)

# ------------------------------------------------------------------ 7. Relatório
def md(df, index=False):
    df = df.reset_index() if index else df
    h = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns) + '\n'
    return h + '\n'.join('| ' + ' | '.join('' if pd.isna(v) else (f'{v:.4f}' if isinstance(v, float) else str(v)) for v in r) + ' |' for r in df.itertuples(index=False))


def fmt(x, k=4):
    return '–' if pd.isna(x) else f'{x:.{k}f}'


L = ['# RESULTADOS_ROBUSTEZ2', '',
     f'Data: {time.strftime("%d/%m/%Y %H:%M")}. Tempo: {time.time() - T0:.0f} s. Hiperparâmetros reaproveitados de `hiperparametros.json` (Optuna não executado). '
     'p-valores: teste t sobre as 9 médias anuais da diferença de perdas (8 g.l.). Q1 = regressão na mediana.', '',
     f'**Trava (rodada 2016 de ΔLL/AT):** {TRAVA}. Diferenças máximas: ' + ', '.join(f'{k} {v:.1e}' for k, v in dif.items()) + '.', '',
     f'**RF com perda absoluta:** {"incluído" if rf_l1_ok else "pulado"} ({rf_l1_seg:.0f} s na primeira rodada).', '',
     '## 1. Variantes (y winsorizado)', '',
     '| Variante | Alvo | Modelo | MAE | Ganho s/ Naïve (%) | Ganho médio rodadas (%) | p abs vs Naïve | p quad vs Naïve | p abs vs Q1 | p abs vs V0 | p quad vs V0 |',
     '|---|---|---|---|---|---|---|---|---|---|---|']
for _, r in R[R.Avaliacao == 'winsorizado'].iterrows():
    L.append(f"| {r.Variante} | {r.Alvo} | {r.Modelo} | {fmt(r.MAE)} | {r.Ganho_MAE_Naive_pct:.1f} | {r.Ganho_MAE_Naive_rodadas_pct:.1f} | "
             f"{fmt(r.p_abs_vs_Naive, 3)} | {fmt(r.p_quad_vs_Naive, 3)} | {fmt(r.p_abs_vs_Q1, 3)} | {fmt(r.get('p_abs_vs_V0'), 3)} | {fmt(r.get('p_quad_vs_V0'), 3)} |")
L += ['', '## 2. V0 e V1 contra o y bruto', '',
      '| Variante | Alvo | Modelo | MAE | Ganho s/ Naïve (%) | p abs vs Naïve | p abs vs Q1 | p abs vs V0 |', '|---|---|---|---|---|---|---|---|']
for _, r in R[R.Avaliacao == 'bruto'].iterrows():
    L.append(f"| {r.Variante} | {r.Alvo} | {r.Modelo} | {fmt(r.MAE)} | {r.Ganho_MAE_Naive_pct:.1f} | {fmt(r.p_abs_vs_Naive, 3)} | {fmt(r.p_abs_vs_Q1, 3)} | {fmt(r.get('p_abs_vs_V0'), 3)} |")
L += ['', '## 3. SHAP do Random Forest (10 primeiras variáveis)', '']
for (v, t) in SHAP_RF:
    s = S[(S.Variante == v) & (S.Alvo == NOME[t])].head(10)
    L.append(f"- **{v} {NOME[t]}** (estabilidade entre rodadas, Spearman médio {estab[(v, t)]:.2f}): " +
             '; '.join(f"{x.Variavel} {x.mean_abs_shap:.4f}" for x in s.itertuples()))
L += ['', '## 4. Painel: CFO/AT = Accruals/AT (especificação 2) e perda de observações', '', md(PW), '',
      md(PF.pivot(index='Variavel', columns='Alvo', values='faltantes'), index=True), '',
      '## 5. Tabela 10: n por cenário', '', md(N10), '',
      '## 6. PL ≤ 0', '', md(PL), '',
      '## 7. Coeficientes e erros-padrão do painel (de ols_painel.csv)', '', md(painel_tab), '']
open(os.path.join(OUTR, 'RESULTADOS_ROBUSTEZ2.md'), 'w', encoding='utf-8').write('\n'.join(L))

print('\n=== RESUMO ===')
print('Trava:', TRAVA)
print(R[(R.Avaliacao == 'winsorizado') & R.Variante.isin(['V0', 'V1', 'V3'])]
      .pivot_table(index=['Variante', 'Modelo'], columns='Alvo', values='Ganho_MAE_Naive_pct').round(1).to_string())
print(f'\nConcluído em {time.time() - T0:.0f} s. Envie ao Claude: resultados_v10_robustez2/RESULTADOS_ROBUSTEZ2.md')
