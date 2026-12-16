# -*- coding: utf-8 -*-
"""Pipeline v10 - correcoes da banca de qualificacao (Italo Cruz).

Tres variaveis dependentes escaladas pelo ativo total (dLL/AT, dEBITDA/AT, FCL/AT),
benchmarks ingenuos (Naive e media historica), baseline linear (OLS), Random Forest,
XGBoost e LightGBM, janela expansiva, sensibilidade a outliers, condicoes de fronteira,
grupo financeiro, OLS em painel com EP clusterizados, SHAP e DoWhy exploratorio.
Todos os numeros do capitulo 4 da v10 saem deste script.
"""
import os, re, sys, json, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import optuna
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
N_TRIALS = int(os.environ.get('N_TRIALS', 20))
ANOS_TREINO_MIN = 5
AT_MIN = 10_000  # R$ mil = R$ 10 milhoes
EXCEL = sys.argv[1]
OUT = sys.argv[2]
TAB = os.path.join(OUT, 'tabelas'); FIG = os.path.join(OUT, 'figuras')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
np.random.seed(SEED)
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ---------------------------------------------------------------- 1. Dados
VARMAP = {'Ativo Tot': 'AT', 'Patrim Liq': 'PL', 'Lucro Liquido': 'LL', 'Lucro Bruto': 'LB',
          'CaixaEEqCx': 'EECX', 'Estoques': 'EST', 'PasCir': 'PC', 'Div Tt Bruta': 'DTB',
          'EBITDA': 'EBITDA', 'PU': 'P', 'FCL': 'FCL', 'Receita': 'REC', 'Capex': 'CAPEX',
          'Com fix dif': 'INVFIX'}

def ano_da_coluna(s):
    m = re.search(r'(20\d{2})', s)
    if m: return int(m.group(1))
    m = re.search(r'DAEFA (\d{2})', s) or re.search(r'31Dez(\d{2})', s)
    return 2000 + int(m.group(1)) if m else None

raw = pd.read_excel(EXCEL, header=3)
raw.columns = [str(c) for c in raw.columns]
col = lambda pref: next(c for c in raw.columns if c.startswith(pref))
meta_cols = {'Nome': 'Nome', col('Código'): 'Ticker', col('CNPJ'): 'CNPJ',
             col('Setor\nEconomatica'): 'Setor', col('Setor Econômico'): 'SetorB3',
             col('Segmento listagem'): 'Segmento'}
raw = raw.replace('-', np.nan)
valmap = {}
for c in raw.columns:
    var = c.split('\n')[0].strip()
    if var in VARMAP and not c.endswith('.1'):
        a = ano_da_coluna(c)
        if a: valmap[c] = (VARMAP[var], a)
log('colunas de valores mapeadas:', len(valmap))
raw['firm'] = raw[col('CNPJ')].fillna(raw['Nome']).astype(str)
long = raw.melt(id_vars=['firm'], value_vars=list(valmap), var_name='col', value_name='v')
long['var'] = long['col'].map(lambda c: valmap[c][0]); long['Ano'] = long['col'].map(lambda c: valmap[c][1])
long['v'] = pd.to_numeric(long['v'], errors='coerce')
long = long.dropna(subset=['v'])
pan = long.groupby(['firm', 'Ano', 'var'])['v'].first().unstack('var')
meta = raw.rename(columns=meta_cols).groupby('firm')[list(meta_cols.values())].first()

# escalas: Capex em reais -> milhares; Receita 2010 conferida
pan['CAPEX'] = pan['CAPEX'] / 1000.0
r = (pan.xs(2010, level='Ano')['REC'] / pan.xs(2011, level='Ano')['REC']).replace([np.inf, -np.inf], np.nan).dropna()
log('mediana Receita2010/Receita2011:', round(float(r.median()), 3))
if r.median() > 100:
    idx = pan.index.get_level_values('Ano') == 2010
    pan.loc[idx, 'REC'] = pan.loc[idx, 'REC'] / 1000.0; log('Receita 2010 convertida para milhares')

firms = pan.index.get_level_values('firm').unique()
full = pd.MultiIndex.from_product([firms, range(2010, 2026)], names=['firm', 'Ano'])
pan = pan.reindex(full).reset_index()
pan = pan.merge(meta, left_on='firm', right_index=True, how='left')
FIN = ['Finanças e Seguros', 'Fundos']
pan['Financeira'] = pan['Setor'].isin(FIN)

def seg(s):
    s = str(s)
    if s == 'Novo Mercado': return 'NM'
    if 'Nível 2' in s: return 'N2'
    if s == 'Nível 1': return 'N1'
    if s == 'Tradicional': return 'Tradicional'
    return 'Outros'
pan['Seg'] = pan['Segmento'].map(seg)
pan['GovAlta'] = pan['Seg'].isin(['NM', 'N2']).astype(int)

# ---------------------------------------------------------------- 2. Variaveis
pan = pan.sort_values(['firm', 'Ano']).reset_index(drop=True)
g = pan.groupby('firm')
for v in ['AT', 'LL', 'EBITDA', 'REC', 'LB']:
    pan[v + '_lag'] = g[v].shift(1)
for v in ['LL', 'EBITDA', 'FCL']:
    pan[v + '_lead'] = g[v].shift(-1)
pos = lambda s: s.where(s > 0)
pan['FCO'] = pan['FCL'] + pan['CAPEX']
pan['Y_LL'] = (pan['LL_lead'] - pan['LL']) / pos(pan['AT'])
pan['Y_EBITDA'] = (pan['EBITDA_lead'] - pan['EBITDA']) / pos(pan['AT'])
pan['Y_FCL'] = pan['FCL_lead'] / pos(pan['AT'])
pan['Y_PCT'] = (pan['LL_lead'] - pan['LL']) / pan['LL'].abs()
F = {}
F['ROA'] = pan['LL'] / pos(pan['AT'])
F['ROE'] = pan['LL'] / pos(pan['PL'])
F['EBITDA_AT'] = pan['EBITDA'] / pos(pan['AT'])
F['LB_AT'] = pan['LB'] / pos(pan['AT'])
F['MargemLiq'] = pan['LL'] / pos(pan['REC'])
F['MargemEBITDA'] = pan['EBITDA'] / pos(pan['REC'])
F['Giro'] = pan['REC'] / pos(pan['AT'])
F['LiqImediata'] = pan['EECX'] / pos(pan['PC'])
F['EstoqueAtivo'] = pan['EST'] / pos(pan['AT'])
F['EndivTotal'] = pan['DTB'] / pos(pan['AT'])
F['DividaPL'] = pan['DTB'] / pos(pan['PL'])
F['CaixaAtivo'] = pan['EECX'] / pos(pan['AT'])
F['FCL_AT'] = pan['FCL'] / pos(pan['AT'])
F['CFO_AT'] = pan['FCO'] / pos(pan['AT'])
F['Accruals_AT'] = (pan['LL'] - pan['FCO']) / pos(pan['AT'])
F['Capex_AT'] = pan['CAPEX'] / pos(pan['AT'])
F['VarRec'] = (pan['REC'] - pan['REC_lag']) / pan['REC_lag'].abs()
F['dLL_AT'] = (pan['LL'] - pan['LL_lag']) / pos(pan['AT_lag'])
F['dEBITDA_AT'] = (pan['EBITDA'] - pan['EBITDA_lag']) / pos(pan['AT_lag'])
F['Tamanho'] = np.log(pos(pan['AT']))
F['Prejuizo'] = (pan['LL'] < 0).astype(float).where(pan['LL'].notna())
for k, v in F.items():
    pan[k] = v.replace([np.inf, -np.inf], np.nan)
for t in ['Y_LL', 'Y_EBITDA', 'Y_FCL', 'Y_PCT']:
    pan[t] = pan[t].replace([np.inf, -np.inf], np.nan)
FEATS = list(F)
NUM_NOT_DUMMY = [f for f in FEATS if f != 'Prejuizo']
TARGETS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}

# ---------------------------------------------------------------- 3. Amostra (funil)
funil = []
base = pan[(pan['Ano'] >= 2011) & (pan['Ano'] <= 2024)]
funil.append(('Empresas-ano possíveis 2011–2024 (todas as empresas da planilha)', len(base), base['firm'].nunique()))
b1 = base[base['AT'].notna() & base['LL'].notna()]
funil.append(('Com ativo total e lucro líquido em t', len(b1), b1['firm'].nunique()))
b2 = b1[~b1['Financeira']]
funil.append(('Excluídas as financeiras e fundos', len(b2), b2['firm'].nunique()))
b3 = b2[b2['AT'] >= AT_MIN]
funil.append(('Ativo total ≥ R$ 10 milhões', len(b3), b3['firm'].nunique()))
b4 = b3[b3['AT_lag'].notna() & b3['LL_lag'].notna()]
funil.append(('Com dados de t−1 (defasagens)', len(b4), b4['firm'].nunique()))
NF = b4.copy()
for t, nome in TARGETS.items():
    s = NF[NF[t].notna()]
    funil.append((f'Amostra final com {nome} em t+1', len(s), s['firm'].nunique()))
funil = pd.DataFrame(funil, columns=['Etapa', 'Obs. empresa-ano', 'Empresas'])
funil.to_csv(os.path.join(TAB, 'funil_amostra.csv'), index=False)
log(funil.to_string())
canc = NF.groupby('firm')['Ano'].max()
log('empresas sem observacao em 2024 (saida/cancelamento):', int((canc < 2024).sum()), 'de', len(canc))

# problema do sinal / base perto de zero na variavel original
pct = NF[NF['Y_PCT'].notna()]
diag_pct = {
    'obs': len(pct),
    'LL_t_negativo_%': 100 * (pct['LL'] < 0).mean(),
    'troca_de_sinal_%': 100 * (np.sign(pct['LL']) != np.sign(pct['LL_lead'])).mean(),
    'abs_var_maior_100pct_%': 100 * (pct['Y_PCT'].abs() > 1).mean(),
    'abs_LL_t_menor_1pct_AT_%': 100 * ((pct['LL'].abs() / pct['AT']) < 0.01).mean(),
    'Y_PCT_min': pct['Y_PCT'].min(), 'Y_PCT_max': pct['Y_PCT'].max(),
}
log('diagnostico variavel original:', diag_pct)

# ---------------------------------------------------------------- 4. Pre-processamento
def limites_winsor(df, cols, p, min_grupo=30):
    lim = {}
    for c in cols:
        lc = {'__g__': (df[c].quantile(p[0]), df[c].quantile(p[1]))}
        for s, gr in df.groupby('Setor'):
            if gr[c].notna().sum() >= min_grupo:
                lc[s] = (gr[c].quantile(p[0]), gr[c].quantile(p[1]))
        lim[c] = lc
    return lim

def aplica_winsor(df, lim):
    df = df.copy()
    for c, lc in lim.items():
        lo = df['Setor'].map(lambda s: lc.get(s, lc['__g__'])[0]).astype(float)
        hi = df['Setor'].map(lambda s: lc.get(s, lc['__g__'])[1]).astype(float)
        df[c] = df[c].clip(lower=lo, upper=hi)
    return df

def preparar(tr, te, target, feats, cenario):
    tr = tr.copy(); te = te.copy()
    num = [f for f in feats if f != 'Prejuizo']
    if cenario in ('winsor_1_99', 'winsor_5_95_iqr'):
        p = (0.01, 0.99) if cenario == 'winsor_1_99' else (0.05, 0.95)
        lim = limites_winsor(tr, num + [target], p)
        tr = aplica_winsor(tr, lim); te = aplica_winsor(te, lim)
    if cenario == 'winsor_5_95_iqr':
        q1, q3 = tr[target].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        tr = tr[tr[target].between(lo, hi)]; te = te[te[target].between(lo, hi)]
    med = tr[feats].median()
    tr[feats] = tr[feats].fillna(med); te[feats] = te[feats].fillna(med)
    return tr, te

def dummies(tr, te):
    cats = ['Setor', 'Seg']
    D = pd.get_dummies(pd.concat([tr[cats], te[cats]], keys=['tr', 'te']).astype(str), drop_first=True, dtype=float)
    return D.loc['tr'].set_index(tr.index), D.loc['te'].set_index(te.index)

def vif_select(X, thr=5.0):
    cols = list(X.columns)
    while len(cols) > 2:
        Xc = sm.add_constant(X[cols].values)
        v = [variance_inflation_factor(Xc, i + 1) for i in range(len(cols))]
        if max(v) <= thr: break
        cols.pop(int(np.argmax(v)))
    return cols

def tune(nome, Xs, ys, Xv, yv):
    def obj(trial):
        if nome == 'XGBoost':
            m = xgb.XGBRegressor(n_estimators=trial.suggest_int('n_estimators', 50, 400),
                learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                max_depth=trial.suggest_int('max_depth', 2, 8), subsample=trial.suggest_float('subsample', 0.6, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
                min_child_weight=trial.suggest_int('min_child_weight', 1, 20),
                reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10, log=True), random_state=SEED, n_jobs=4)
        elif nome == 'LightGBM':
            m = lgb.LGBMRegressor(n_estimators=trial.suggest_int('n_estimators', 50, 400),
                learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                max_depth=trial.suggest_int('max_depth', 2, 8), num_leaves=trial.suggest_int('num_leaves', 4, 64),
                subsample=trial.suggest_float('subsample', 0.6, 1.0), subsample_freq=1,
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
                min_child_samples=trial.suggest_int('min_child_samples', 5, 60),
                reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10, log=True), random_state=SEED, n_jobs=4, verbose=-1)
        else:
            m = RandomForestRegressor(n_estimators=trial.suggest_int('n_estimators', 100, 400),
                max_depth=trial.suggest_int('max_depth', 3, 16), min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 30),
                max_features=trial.suggest_float('max_features', 0.3, 1.0), random_state=SEED, n_jobs=4)
        m.fit(Xs, ys)
        return float(np.sqrt(np.mean((yv - m.predict(Xv)) ** 2)))
    st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS)
    return st.best_params

def build(nome, p):
    if nome == 'XGBoost': return xgb.XGBRegressor(**p, random_state=SEED, n_jobs=4)
    if nome == 'LightGBM': return lgb.LGBMRegressor(**p, subsample_freq=1, random_state=SEED, n_jobs=4, verbose=-1)
    return RandomForestRegressor(**p, random_state=SEED, n_jobs=4)

FIXOS = {'XGBoost': dict(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=5),
         'LightGBM': dict(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=8, subsample=0.8, colsample_bytree=0.8, min_child_samples=20),
         'RandomForest': dict(n_estimators=300, max_depth=8, min_samples_leaf=10, max_features=0.5)}
ML = ['RandomForest', 'XGBoost', 'LightGBM']
MODELOS = ['Naive', 'MediaHist', 'OLS'] + ML

# ---------------------------------------------------------------- 5. Janela expansiva
def rodar(df, target, feats, cenario='winsor_1_99', tunar=True, params_cache=None, usar_dummies=True,
          modelos=MODELOS, guardar_shap=False, naive_col=None):
    df = df[df[target].notna()].copy()
    anos = sorted(df['Ano'].unique())
    testes = [a for a in anos if a >= anos[0] + ANOS_TREINO_MIN]
    preds, params_out, shap_out = [], {}, []
    for T in testes:
        tr0 = df[df['Ano'] < T]; te0 = df[df['Ano'] == T]
        if len(te0) == 0: continue
        tr, te = preparar(tr0, te0, target, feats, cenario)
        if len(te) == 0: continue
        sc = RobustScaler().fit(tr[feats])
        Xtr = pd.DataFrame(sc.transform(tr[feats]), columns=feats, index=tr.index)
        Xte = pd.DataFrame(sc.transform(te[feats]), columns=feats, index=te.index)
        if usar_dummies:
            Dtr, Dte = dummies(tr, te)
        else:
            Dtr = pd.DataFrame(index=tr.index); Dte = pd.DataFrame(index=te.index)
        Xtr_all = pd.concat([Xtr, Dtr], axis=1); Xte_all = pd.concat([Xte, Dte], axis=1)
        ytr, yte = tr[target].values, te[target].values
        out = pd.DataFrame({'firm': te['firm'].values, 'Ano': T, 'AnoPrevisto': T + 1, 'y': yte,
                            'Setor': te['Setor'].values, 'Seg': te['Seg'].values, 'Prejuizo': te0.loc[te.index, 'LL'].lt(0).values,
                            'media_treino': ytr.mean()})
        lo, hi = np.min(ytr), np.max(ytr)
        if 'Naive' in modelos:
            if naive_col is None:
                out['Naive'] = 0.0
            else:
                nv = te0.loc[te.index, naive_col].fillna(ytr.mean()).values
                out['Naive'] = np.clip(nv, lo, hi) if cenario != 'sem_tratamento' else nv
        if 'MediaHist' in modelos:
            fm = tr.groupby('firm')[target].mean()
            out['MediaHist'] = te['firm'].map(fm).fillna(ytr.mean()).values
        if 'OLS' in modelos:
            cols = vif_select(Xtr[[c for c in feats if c != 'Prejuizo']]) + (['Prejuizo'] if 'Prejuizo' in feats else [])
            Ztr = pd.concat([Xtr[cols], Dtr], axis=1); Zte = pd.concat([Xte[cols], Dte], axis=1)
            ols = LinearRegression().fit(Ztr, ytr); out['OLS'] = ols.predict(Zte)
        for nome in [m for m in modelos if m in ML]:
            if tunar:
                sub = tr['Ano'] < tr['Ano'].max()
                p = tune(nome, Xtr_all[sub.values], ytr[sub.values], Xtr_all[~sub.values], ytr[~sub.values])
            elif params_cache is not None:
                p = params_cache[(nome, T)]
            else:
                p = FIXOS[nome]
            params_out[(nome, T)] = p
            m = build(nome, p).fit(Xtr_all, ytr)
            out[nome] = m.predict(Xte_all)
            if guardar_shap and nome in ('XGBoost', 'LightGBM'):
                import shap
                sv = shap.TreeExplainer(m).shap_values(Xte_all)
                shap_out.append((nome, T, pd.DataFrame(sv, columns=Xte_all.columns, index=te.index), te[Xte_all.columns.intersection(feats)].copy()))
        preds.append(out)
    return pd.concat(preds, ignore_index=True), params_out, shap_out

def metricas(P, modelos):
    rows = []
    for (T), gr in P.groupby('AnoPrevisto'):
        mse_n = np.mean((gr['y'] - gr['Naive']) ** 2) if 'Naive' in gr else np.nan
        mae_n = np.mean(np.abs(gr['y'] - gr['Naive'])) if 'Naive' in gr else np.nan
        den = np.sum((gr['y'] - gr['media_treino']) ** 2)
        for m in modelos:
            e = gr['y'] - gr[m]
            rows.append(dict(AnoPrevisto=T, Modelo=m, n=len(gr), MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                             R2_OOS=1 - np.sum(e ** 2) / den, Skill_MSE=1 - np.mean(e ** 2) / mse_n, Skill_MAE=1 - np.mean(np.abs(e)) / mae_n))
    return pd.DataFrame(rows)

def resumo(P, modelos):
    M = metricas(P, modelos)
    agg = M.groupby('Modelo').agg(MAE=('MAE', 'mean'), MAE_dp=('MAE', 'std'), RMSE=('RMSE', 'mean'), RMSE_dp=('RMSE', 'std'),
                                 R2_OOS=('R2_OOS', 'mean'), Skill_MSE=('Skill_MSE', 'mean'), Skill_MAE=('Skill_MAE', 'mean'))
    pooled = []
    den = np.sum((P['y'] - P['media_treino']) ** 2)
    for m in modelos:
        e = P['y'] - P[m]
        pooled.append(dict(Modelo=m, MAE_pool=np.mean(np.abs(e)), RMSE_pool=np.sqrt(np.mean(e ** 2)), R2_OOS_pool=1 - np.sum(e ** 2) / den))
    agg = agg.join(pd.DataFrame(pooled).set_index('Modelo')).reindex(modelos)
    return M, agg

def teste_perdas(P, modelos, ref):
    rows = []
    for m in modelos:
        if m == ref: continue
        for perda, f in [('quadratica', lambda e: e ** 2), ('absoluta', np.abs)]:
            d = f(P['y'] - P[m]) - f(P['y'] - P[ref])
            res = sm.OLS(d.values, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(P['firm'])[0]})
            rows.append(dict(Modelo=m, Referencia=ref, Perda=perda, Dif_media=float(res.params[0]), t=float(res.tvalues[0]), p_valor=float(res.pvalues[0])))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- 6. Execucao principal
RES = {'diag_pct': diag_pct}
desc_rows = []
for t, nome in TARGETS.items():
    s = NF[NF[t].notna()][t]
    desc_rows.append(dict(Variavel=nome, n=len(s), media=s.mean(), dp=s.std(), p1=s.quantile(.01), mediana=s.median(), p99=s.quantile(.99), min=s.min(), max=s.max()))
s = NF[NF['Y_PCT'].notna()]['Y_PCT']
desc_rows.append(dict(Variavel='ΔLL/|LL| (v9)', n=len(s), media=s.mean(), dp=s.std(), p1=s.quantile(.01), mediana=s.median(), p99=s.quantile(.99), min=s.min(), max=s.max()))
pd.DataFrame(desc_rows).to_csv(os.path.join(TAB, 'descritivas_alvos.csv'), index=False)
desc_f = NF[FEATS].describe(percentiles=[.01, .5, .99]).T
desc_f.to_csv(os.path.join(TAB, 'descritivas_features.csv'))

NAIVE_COL = {'Y_LL': None, 'Y_EBITDA': None, 'Y_FCL': 'FCL_AT'}
principais, params_all, shap_all, sens_rows, cond_rows, testes_rows = {}, {}, {}, [], [], []
for t, nome in TARGETS.items():
    t0 = time.time()
    P, prm, shp = rodar(NF, t, FEATS, 'winsor_1_99', tunar=True, guardar_shap=True, naive_col=NAIVE_COL[t])
    principais[t] = P; params_all[t] = prm; shap_all[t] = shp
    P.to_csv(os.path.join(TAB, f'previsoes_{t}.csv'), index=False)
    M, agg = resumo(P, MODELOS)
    M.to_csv(os.path.join(TAB, f'metricas_por_rodada_{t}.csv'), index=False)
    agg.to_csv(os.path.join(TAB, f'metricas_{t}.csv'))
    log(f'\n=== {nome} (principal) {time.time()-t0:.0f}s'); log(agg.round(4).to_string())
    for ref in ['OLS', 'Naive']:
        testes_rows.append(teste_perdas(P, MODELOS, ref).assign(Alvo=nome))
    # sensibilidade (mesmos hiperparametros)
    for cen in ['sem_tratamento', 'winsor_5_95_iqr']:
        Ps, _, _ = rodar(NF, t, FEATS, cen, tunar=False, params_cache=prm, naive_col=NAIVE_COL[t])
        _, ag = resumo(Ps, MODELOS)
        for m in MODELOS:
            sens_rows.append(dict(Alvo=nome, Cenario=cen, Modelo=m, n=len(Ps), MAE=ag.loc[m, 'MAE_pool'], RMSE=ag.loc[m, 'RMSE_pool'], R2_OOS=ag.loc[m, 'R2_OOS_pool']))
    for m in MODELOS:
        sens_rows.append(dict(Alvo=nome, Cenario='winsor_1_99', Modelo=m, n=len(P), MAE=agg.loc[m, 'MAE_pool'], RMSE=agg.loc[m, 'RMSE_pool'], R2_OOS=agg.loc[m, 'R2_OOS_pool']))
    # condicoes de fronteira
    P['Periodo'] = pd.cut(P['AnoPrevisto'], [0, 2019, 2021, 2100], labels=['Pré-COVID (2017–2019)', 'COVID (2020–2021)', 'Pós-COVID (2022–2025)'])
    P['Governanca'] = np.where(P['Seg'].isin(['NM', 'N2']), 'NM/N2', 'N1/Tradicional/Outros')
    P['Resultado_t'] = np.where(P['Prejuizo'], 'Prejuízo em t', 'Lucro em t')
    top_set = P['Setor'].value_counts().head(6).index
    P['SetorTop'] = np.where(P['Setor'].isin(top_set), P['Setor'], 'Demais setores')
    for dim in ['Periodo', 'Governanca', 'Resultado_t', 'SetorTop']:
        for lvl, gr in P.groupby(dim):
            row = dict(Alvo=nome, Dimensao=dim, Grupo=str(lvl), n=len(gr))
            for m in MODELOS: row[m] = np.mean(np.abs(gr['y'] - gr[m]))
            cond_rows.append(row)
pd.concat(testes_rows).to_csv(os.path.join(TAB, 'testes_perdas.csv'), index=False)
pd.DataFrame(sens_rows).to_csv(os.path.join(TAB, 'sensibilidade_outliers.csv'), index=False)
pd.DataFrame(cond_rows).to_csv(os.path.join(TAB, 'condicoes_mae.csv'), index=False)
json.dump({t: {f'{k[0]}_{k[1]}': v for k, v in d.items()} for t, d in params_all.items()}, open(os.path.join(TAB, 'hiperparametros.json'), 'w'), indent=1, default=float)

# ---------------------------------------------------------------- 7. Financeiras x nao financeiras (dLL/AT)
FEATS_FIN = ['ROA', 'ROE', 'dLL_AT', 'Tamanho', 'Prejuizo', 'CaixaAtivo']
FINB = pan[(pan['Ano'].between(2011, 2024)) & pan['Financeira'] & pan['AT'].ge(AT_MIN) & pan['AT_lag'].notna() & pan['LL_lag'].notna()].copy()
grupos = []
for gnome, dfg in [('Não financeiras', NF), ('Financeiras', FINB)]:
    Pg, _, _ = rodar(dfg, 'Y_LL', FEATS_FIN, 'winsor_1_99', tunar=False, usar_dummies=False)
    _, ag = resumo(Pg, MODELOS)
    for m in MODELOS:
        grupos.append(dict(Grupo=gnome, Modelo=m, n=len(Pg), empresas=Pg['firm'].nunique(), MAE=ag.loc[m, 'MAE_pool'], RMSE=ag.loc[m, 'RMSE_pool'], R2_OOS=ag.loc[m, 'R2_OOS_pool'], Skill_MSE=ag.loc[m, 'Skill_MSE']))
grupos = pd.DataFrame(grupos); grupos.to_csv(os.path.join(TAB, 'grupos_financeiras.csv'), index=False)
log('\n=== grupos'); log(grupos.round(4).to_string())

# ---------------------------------------------------------------- 8. Variavel original da v9 (comparacao)
Pp, _, _ = rodar(NF, 'Y_PCT', FEATS, 'winsor_1_99', tunar=False, modelos=['Naive', 'MediaHist', 'OLS', 'LightGBM'])
_, agp = resumo(Pp, ['Naive', 'MediaHist', 'OLS', 'LightGBM'])
agp.to_csv(os.path.join(TAB, 'metricas_Y_PCT_v9.csv')); log('\n=== Y_PCT'); log(agp.round(4).to_string())

# ---------------------------------------------------------------- 9. OLS em painel (inferencia)
pain_rows = []
W = NF.copy()
for c in NUM_NOT_DUMMY + list(TARGETS):
    lo, hi = W[c].quantile([.01, .99]); W[c] = W[c].clip(lo, hi)
specs = {'(1) Persistência': '{y} ~ ROA + Prejuizo + ROA:Prejuizo + dLL_AT + Tamanho + EndivTotal + C(Setor) + C(Ano)',
         '(2) Caixa × accruals': '{y} ~ CFO_AT + Accruals_AT + Prejuizo + dLL_AT + Tamanho + EndivTotal + C(Setor) + C(Ano)'}
for t, nome in TARGETS.items():
    for sp, f in specs.items():
        d = W.dropna(subset=[t, 'ROA', 'CFO_AT', 'Accruals_AT', 'dLL_AT', 'Tamanho', 'EndivTotal', 'Prejuizo'])
        r = smf.ols(f.format(y=t), data=d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d['firm'])[0]})
        for v in r.params.index:
            if v.startswith('C(') or v == 'Intercept': continue
            pain_rows.append(dict(Alvo=nome, Especificacao=sp, Variavel=v, Coef=r.params[v], EP=r.bse[v], p_valor=r.pvalues[v], n=int(r.nobs), R2=r.rsquared))
pain = pd.DataFrame(pain_rows); pain.to_csv(os.path.join(TAB, 'ols_painel.csv'), index=False)
log('\n=== painel'); log(pain.round(4).to_string())

# ---------------------------------------------------------------- 10. SHAP (pooled OOS)
import shap
shap_rank = {}
for t, nome in TARGETS.items():
    ag = pd.read_csv(os.path.join(TAB, f'metricas_{t}.csv'), index_col=0)
    best = 'XGBoost' if ag.loc['XGBoost', 'MAE_pool'] <= ag.loc['LightGBM', 'MAE_pool'] else 'LightGBM'
    lst = [x for x in shap_all[t] if x[0] == best]
    SV = pd.concat([x[2] for x in lst]); XV = pd.concat([x[3] for x in lst])
    SVf = SV[[c for c in FEATS if c in SV.columns]]
    imp = SVf.abs().mean().sort_values(ascending=False)
    per_round = pd.DataFrame({x[1]: x[2][SVf.columns].abs().mean() for x in lst})
    rho = per_round.rank().corr(method='spearman').values
    estab = float(np.nanmean(rho[np.triu_indices_from(rho, 1)]))
    shap_rank[t] = dict(modelo=best, imp=imp, estab=estab)
    pd.DataFrame({'mean_abs_shap': imp}).to_csv(os.path.join(TAB, f'shap_{t}.csv'))
    plt.figure()
    shap.summary_plot(SVf.values, XV[SVf.columns], max_display=12, show=False)
    plt.title(f'SHAP – {nome} ({best}, previsões fora da amostra)', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f'shap_{t}.png'), dpi=200); plt.close()
R = pd.DataFrame({TARGETS[t]: d['imp'].rank(ascending=False) for t, d in shap_rank.items()})
rho_alvos = R.corr(method='spearman'); rho_alvos.to_csv(os.path.join(TAB, 'shap_spearman_entre_alvos.csv'))
log('\n=== SHAP'); [log(TARGETS[t], d['modelo'], 'estab', round(d['estab'], 3), d['imp'].head(6).round(4).to_dict()) for t, d in shap_rank.items()]

# ---------------------------------------------------------------- 11. DoWhy exploratorio
from dowhy import CausalModel
CAUSAL = [
    dict(nome='Investimento → ΔEBITDA', T='Capex_AT', Y='Y_EBITDA', W=['Tamanho', 'ROA', 'CaixaAtivo', 'EndivTotal', 'VarRec', 'Giro']),
    dict(nome='Endividamento → ΔLL', T='EndivTotal', Y='Y_LL', W=['Tamanho', 'ROA', 'Giro', 'CaixaAtivo', 'Capex_AT', 'Prejuizo']),
    dict(nome='Governança (NM/N2) → ΔLL', T='GovAlta', Y='Y_LL', W=['Tamanho', 'ROA', 'EndivTotal', 'Prejuizo']),
]
causal_rows = []
for c in CAUSAL:
    cols = [c['T'], c['Y']] + c['W']
    d = W.dropna(subset=cols).copy()
    sd = 1.0
    if c['T'] != 'GovAlta':
        sd = d[c['T']].std(); d[c['T']] = (d[c['T']] - d[c['T']].mean()) / sd
    Ddum = pd.get_dummies(d[['Setor']].astype(str).assign(Ano=d['Ano'].astype(str)), drop_first=True, dtype=float)
    Ddum.columns = [f'fe{i}' for i in range(Ddum.shape[1])]
    d = pd.concat([d[cols].reset_index(drop=True), Ddum.reset_index(drop=True)], axis=1)
    if c['T'] == 'GovAlta': d['GovAlta'] = d['GovAlta'].astype(bool)
    cm = CausalModel(data=d, treatment=c['T'], outcome=c['Y'], common_causes=c['W'] + list(Ddum.columns), proceed_when_unidentified=True)
    est_id = cm.identify_effect()
    est = cm.estimate_effect(est_id, method_name='backdoor.linear_regression', test_significance=True)
    try:
        ci = est.get_confidence_intervals(); lo_ci, hi_ci = float(np.ravel(ci)[0]), float(np.ravel(ci)[1])
    except Exception:
        lo_ci = hi_ci = np.nan
    row = dict(Analise=c['nome'], Tratamento=c['T'], Resultado=TARGETS[c['Y']], n=len(d), Efeito=float(est.value), IC95_inf=lo_ci, IC95_sup=hi_ci,
               escala_tratamento='1 desvio-padrão' if c['T'] != 'GovAlta' else 'binário (NM/N2 = 1)')
    for rn, kw in [('placebo', dict(method_name='placebo_treatment_refuter', placebo_type='permute', num_simulations=50)),
                   ('causa_comum_aleatoria', dict(method_name='random_common_cause', num_simulations=50)),
                   ('subamostra_80', dict(method_name='data_subset_refuter', subset_fraction=0.8, num_simulations=50))]:
        try:
            ref = cm.refute_estimate(est_id, est, random_seed=SEED, **kw)
            row[f'{rn}_novo_efeito'] = float(np.ravel(ref.new_effect)[0])
            row[f'{rn}_p'] = float(ref.refutation_result.get('p_value', np.nan)) if ref.refutation_result else np.nan
        except Exception as e:
            log('refutacao falhou', rn, e); row[f'{rn}_novo_efeito'] = np.nan; row[f'{rn}_p'] = np.nan
    causal_rows.append(row)
causal = pd.DataFrame(causal_rows); causal.to_csv(os.path.join(TAB, 'dowhy_exploratorio.csv'), index=False)
log('\n=== DoWhy'); log(causal.round(4).to_string())

# ---------------------------------------------------------------- 12. Figuras
cores = {'Naive': '#7f7f7f', 'MediaHist': '#bcbd22', 'OLS': '#1f77b4', 'RandomForest': '#2ca02c', 'XGBoost': '#d62728', 'LightGBM': '#ff7f0e'}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for i, (t, nome) in enumerate(TARGETS.items()):
    M = pd.read_csv(os.path.join(TAB, f'metricas_por_rodada_{t}.csv'))
    for m in MODELOS:
        s = M[M['Modelo'] == m]; ax[i].plot(s['AnoPrevisto'], s['MAE'], marker='o', ms=3, label=m, color=cores[m])
    ax[i].set_title(nome); ax[i].set_xlabel('Ano previsto'); ax[i].set_ylabel('MAE'); ax[i].grid(alpha=.3)
    ax[i].axvspan(2019.5, 2021.5, color='grey', alpha=.12)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(FIG, 'mae_por_rodada.png'), dpi=200); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, (t, nome) in enumerate(TARGETS.items()):
    ag = pd.read_csv(os.path.join(TAB, f'metricas_{t}.csv'), index_col=0)
    ms = [m for m in MODELOS if m != 'Naive']
    ax[i].bar(ms, [ag.loc[m, 'Skill_MAE'] * 100 for m in ms], color=[cores[m] for m in ms])
    ax[i].axhline(0, color='k', lw=.8); ax[i].set_title(nome); ax[i].set_ylabel('Ganho de MAE sobre o Naïve (%)')
    ax[i].tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'skill_vs_naive.png'), dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
s = NF['Y_PCT'].dropna(); ax[0].hist(s.clip(s.quantile(.005), s.quantile(.995)), bins=80, color='#1f77b4')
ax[0].set_title('ΔLL/|LL| (variável da v9)'); ax[0].set_yscale('log')
s = NF['Y_LL'].dropna(); ax[1].hist(s.clip(s.quantile(.005), s.quantile(.995)), bins=80, color='#2ca02c')
ax[1].set_title('ΔLL/AT (variável da v10)'); ax[1].set_yscale('log')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'distribuicao_alvos.png'), dpi=200); plt.close()

# fluxograma
etapas = ['Economatica\n(1.419 tickers, 2010–2025)', 'Painel empresa-ano\n(CNPJ; classes consolidadas)', 'Filtros\n(não financeiras; AT ≥ R$10 mi)',
          'Variáveis\n(21 preditores em t;\n3 alvos em t+1 ÷ AT_t)', 'Janela expansiva\n(9 rodadas; winsor./mediana\najustados no treino)',
          'Modelos\nNaïve · Média hist. · OLS\nRF · XGBoost · LightGBM', 'QP1: MAE, RMSE, R²oos,\nskill, testes de perdas,\ncondições, sensibilidade',
          'QP2: SHAP\n(previsões fora da amostra)', 'QP3: DoWhy exploratório\n(DAG, refutações)']
fig, ax = plt.subplots(figsize=(15, 3.6)); ax.axis('off')
xs = np.linspace(0.055, 0.945, len(etapas))
for i, (x, e) in enumerate(zip(xs, etapas)):
    ax.text(x, 0.5, e, ha='center', va='center', fontsize=7.6, bbox=dict(boxstyle='round,pad=0.5', fc='#e8f0fa' if i < 6 else '#fdebd3', ec='#335'))
    if i < len(etapas) - 1:
        ax.annotate('', xy=(xs[i + 1] - 0.047, 0.5), xytext=(x + 0.047, 0.5), arrowprops=dict(arrowstyle='->', color='#335'))
plt.savefig(os.path.join(FIG, 'fluxograma_metodo.png'), dpi=200, bbox_inches='tight'); plt.close()

# DAGs
import networkx as nx
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for i, c in enumerate(CAUSAL):
    G = nx.DiGraph(); Tn, Yn = c['T'] + '\n(t)', TARGETS[c['Y']] + '\n(t+1)'
    G.add_edge(Tn, Yn)
    for w in c['W'] + ['Setor', 'Ano']:
        G.add_edge(w + '\n(t)', Tn); G.add_edge(w + '\n(t)', Yn)
    ws = [n for n in G.nodes if n not in (Tn, Yn)]
    posd = {Tn: (0, 0), Yn: (2, 0)}
    for j, w in enumerate(ws): posd[w] = (-0.4 + 2.8 * j / max(1, len(ws) - 1), 1.2)
    nx.draw_networkx(G, posd, ax=ax[i], node_color=['#d62728' if n == Tn else '#1f77b4' if n == Yn else '#dddddd' for n in G.nodes],
                     node_size=1500, font_size=6.5, arrowsize=10, edge_color='#888')
    ax[i].set_title(c['nome'], fontsize=10); ax[i].axis('off')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'dags_dowhy.png'), dpi=200); plt.close()

open(os.path.join(OUT, 'log_execucao.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
log('FIM')
