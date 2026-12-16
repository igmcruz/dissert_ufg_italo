# -*- coding: utf-8 -*-
"""Benchmarks adicionais da v10: reversao a media (R1, R2), lineares regularizados (Ridge, Lasso, Elastic Net)
e regressao na mediana (Q1), com os mesmos dados, rodadas e pre-processamento da v10.

Uso: python src/v10/benchmarks_v10.py <raiz_do_projeto>

- pipeline_v10.py nao tem guarda `__main__`; por isso sao executados, via `ast`, apenas os blocos 1 a 5 do proprio
  arquivo (dados, variaveis, amostra, pre-processamento e definicoes de funcoes), sem modifica-lo e sem treinar
  nenhum modelo. Os argumentos do pipeline apontam para um diretorio temporario (o bloco 3 grava funil_amostra.csv),
  que e apagado ao final.
- RF, XGBoost, LightGBM e OLS da v10 NAO sao retreinados: suas previsoes vem de resultados_v10/tabelas/previsoes_<alvo>.csv.
- Grava apenas em resultados_v10_benchmarks/. Sem graficos.
"""
import ast, contextlib, io, os, shutil, sys, tempfile, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
T0 = time.time()
ROOT = sys.argv[1]
OUT = os.path.join(ROOT, 'resultados_v10_benchmarks'); os.makedirs(OUT, exist_ok=True)
SRC = os.path.join(ROOT, 'resultados_v10', 'tabelas')
LOG = open(os.path.join(OUT, 'log_execucao.txt'), 'w', encoding='utf-8')
def log(s): LOG.write(f'[{time.time() - T0:7.1f}s] {s}\n'); LOG.flush()

# ---------------------------------------------------------------- blocos 1-5 do pipeline_v10.py (sem treino)
pipe_path = os.path.join(ROOT, 'src', 'v10', 'pipeline_v10.py')
tree = ast.parse(open(pipe_path, encoding='utf-8').read())
corte = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'RES' for t in n.targets))
tmp = tempfile.mkdtemp(prefix='pipe_v10_')
argv0 = sys.argv
sys.argv = [pipe_path, os.path.join(ROOT, 'economatica Atualizado.xlsx'), tmp]
ns = {'__name__': 'pipeline_v10_blocos_1_5', '__file__': pipe_path}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(ast.Module(body=tree.body[:corte], type_ignores=[]), pipe_path, 'exec'), ns)
sys.argv = argv0
shutil.rmtree(tmp, ignore_errors=True)
NF, FEATS, preparar, dummies, MIN_ANOS = ns['NF'], ns['FEATS'], ns['preparar'], ns['dummies'], ns['ANOS_TREINO_MIN']
log(f'pipeline blocos 1-5 executados; NF={len(NF)}; FEATS={FEATS}')

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, QuantileRegressor
import statsmodels.api as sm
from scipy import stats

ALVOS = {'Y_LL': 'ΔLL/AT', 'Y_EBITDA': 'ΔEBITDA/AT', 'Y_FCL': 'FCL/AT'}
NIVEL = {'Y_LL': 'ROA', 'Y_EBITDA': 'EBITDA_AT', 'Y_FCL': 'FCL_AT'}
VARIACAO = {'Y_LL': 'dLL_AT', 'Y_EBITDA': 'dEBITDA_AT', 'Y_FCL': 'EBITDA_AT'}
for v in list(NIVEL.values()) + list(VARIACAO.values()) + ['Prejuizo']:
    assert v in FEATS, f'coluna {v} nao existe no pipeline'
GRADE = np.logspace(-4, 1, 20)
REG = {'L1': lambda a: Ridge(alpha=a, random_state=42), 'L2': lambda a: Lasso(alpha=a, max_iter=20000, random_state=42),
       'L3': lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000, random_state=42),
       'Q1': lambda a: QuantileRegressor(quantile=0.5, alpha=a, solver='highs')}
NOVOS = ['R1', 'R2', 'L1', 'L2', 'L3', 'Q1']
NOME = {'Naive': 'Naïve', 'MediaHist': 'Média histórica', 'OLS': 'OLS', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM',
        'R1': 'R1 – Reversão (nível)', 'R2': 'R2 – Reversão com prejuízo', 'L1': 'L1 – Ridge', 'L2': 'L2 – Lasso', 'L3': 'L3 – Elastic Net', 'Q1': 'Q1 – Mediana (L1)'}
EXIST = ['Naive', 'MediaHist', 'OLS', 'RandomForest', 'XGBoost', 'LightGBM']
SIMPLES = ['Naive', 'R1', 'R2', 'OLS', 'L1', 'L2', 'L3', 'Q1']
ML = ['RandomForest', 'XGBoost', 'LightGBM']

def matriz(tr, te, target):
    """Mesmo pre-processamento da v10: preparar (winsor. 1/99 por setor + mediana) -> RobustScaler -> dummies setor/segmento."""
    tr, te = preparar(tr, te, target, FEATS, 'winsor_1_99')
    sc = RobustScaler().fit(tr[FEATS])
    Xtr = pd.DataFrame(sc.transform(tr[FEATS]), columns=FEATS, index=tr.index)
    Xte = pd.DataFrame(sc.transform(te[FEATS]), columns=FEATS, index=te.index)
    Dtr, Dte = dummies(tr, te)
    return tr, te, pd.concat([Xtr, Dtr], axis=1), pd.concat([Xte, Dte], axis=1)

def r2_design(d, t, kind):
    lv = d[NIVEL[t]].values
    if kind == 'R1': return lv.reshape(-1, 1)
    pj = d['Prejuizo'].values
    return np.column_stack([lv, d[VARIACAO[t]].values, pj, lv * pj])

# ---------------------------------------------------------------- rodadas
prev, regs, trava = {}, [], []
for t, nome in ALVOS.items():
    old = pd.read_csv(os.path.join(SRC, f'previsoes_{t}.csv'))
    df = NF[NF[t].notna()].copy()
    anos = sorted(df['Ano'].unique()); testes = [a for a in anos if a >= anos[0] + MIN_ANOS]
    outs = []
    for T in testes:
        tr0, te0 = df[df['Ano'] < T], df[df['Ano'] == T]
        tr, te, Xtr, Xte = matriz(tr0, te0, t)
        ytr = tr[t].values
        o = pd.DataFrame({'firm': te['firm'].values, 'Ano': T, 'y': te[t].values, 'y_bruto': te0.loc[te.index, t].values})
        for k in ['R1', 'R2']:
            o[k] = LinearRegression().fit(r2_design(tr, t, k), ytr).predict(r2_design(te, t, k))
        # validacao com origem movel dentro do treino: ultimos 3 anos com >= 3 anos anteriores
        anos_tr = sorted(tr0['Ano'].unique())
        vals = [v for v in anos_tr if sum(a < v for a in anos_tr) >= 3][-3:]
        folds = []
        for v in vals:
            a0, b0 = tr0[tr0['Ano'] < v], tr0[tr0['Ano'] == v]
            ai, bi, Xa, Xb = matriz(a0, b0, t)
            folds.append((Xa, ai[t].values, Xb, bi[t].values))
        for k, mk in REG.items():
            cv = []
            for a in GRADE:
                cv.append(np.mean([np.mean(np.abs(yb - mk(a).fit(Xa, ya).predict(Xb))) for Xa, ya, Xb, yb in folds]))
            best = float(GRADE[int(np.argmin(cv))])
            o[k] = mk(best).fit(Xtr, ytr).predict(Xte)
            regs.append(dict(Alvo=nome, Ano_teste=T, Ano_previsto=T + 1, Modelo=NOME[k], alpha=best, n_divisoes=len(folds),
                             anos_validacao=','.join(map(str, vals)), MAE_validacao=float(min(cv))))
        outs.append(o); log(f'{nome} rodada {T} ok')
    newp = pd.concat(outs, ignore_index=True)
    m = old[['firm', 'Ano', 'y']].merge(newp[['firm', 'Ano', 'y']], on=['firm', 'Ano'], how='outer', suffixes=('_v10', '_novo'), indicator=True)
    ok_chaves = (m['_merge'] == 'both').all() and len(old) == len(newp)
    dif = float((m['y_v10'] - m['y_novo']).abs().max()) if ok_chaves else np.nan
    rod_ok = sorted(old['Ano'].unique()) == sorted(newp['Ano'].unique())
    trava.append(dict(Alvo=nome, n_previsoes_v10=len(old), n_previsoes_novo=len(newp), chaves_sem_par=int((m['_merge'] != 'both').sum()),
                      rodadas_iguais=rod_ok, dif_max_y=dif, OK=bool(ok_chaves and rod_ok and dif <= 1e-9)))
    prev[t] = old.merge(newp.drop(columns=['y']), on=['firm', 'Ano'], how='left')
    newp[['firm', 'Ano', 'y'] + NOVOS].to_csv(os.path.join(OUT, f'previsoes_bench_{t}.csv'), index=False)
    newp[['firm', 'Ano', 'y_bruto']].to_csv(os.path.join(OUT, f'y_bruto_{t}.csv'), index=False)
trava = pd.DataFrame(trava); trava.to_csv(os.path.join(OUT, 'trava1_chaves_y.csv'), index=False)
pd.DataFrame(regs).to_csv(os.path.join(OUT, 'regularizacao_por_rodada.csv'), index=False)
if not trava['OK'].all():
    print('TRAVA 1 FALHOU'); print(trava.to_string(index=False)); LOG.close(); sys.exit(1)

# ---------------------------------------------------------------- metricas e testes
TODOS = EXIST + NOVOS
def metricas(p, ycol):
    rows = []
    mae_n = np.mean(np.abs(p[ycol] - p['Naive']))
    for m in TODOS:
        e = p[ycol] - p[m]
        por = p.assign(e=e).groupby('AnoPrevisto').apply(lambda g: pd.Series({
            'MAE': np.mean(np.abs(g['e'])), 'RMSE': np.sqrt(np.mean(g['e'] ** 2)),
            'R2': 1 - np.sum(g['e'] ** 2) / np.sum((g[ycol] - g['media_treino']) ** 2),
            'Skill': 1 - np.mean(np.abs(g['e'])) / np.mean(np.abs(g[ycol] - g['Naive']))}))
        rows.append(dict(Modelo=NOME[m], cod=m, MAE_pool=float(np.mean(np.abs(e))), RMSE_pool=float(np.sqrt(np.mean(e ** 2))),
                         Ganho_MAE_vs_Naive_pct=100 * (1 - np.mean(np.abs(e)) / mae_n),
                         MAE_media_rodadas=por['MAE'].mean(), MAE_dp_rodadas=por['MAE'].std(), RMSE_media_rodadas=por['RMSE'].mean(),
                         R2oos_media_rodadas=por['R2'].mean(), Skill_MAE_media_rodadas_pct=100 * por['Skill'].mean()))
    return pd.DataFrame(rows)

def testes(p, ycol, ref):
    rows = []
    g = pd.factorize(p['firm'])[0]
    for m in ML:
        for perda, f in [('absoluta', np.abs), ('quadratica', lambda e: e ** 2)]:
            d = (f(p[ycol] - p[m]) - f(p[ycol] - p[ref])).values
            r = sm.OLS(d, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': g})
            med = pd.Series(d).groupby(p['AnoPrevisto'].values).mean()
            rows.append(dict(Modelo=NOME[m], Referencia=NOME[ref], Perda=perda, Dif_media=float(r.params[0]),
                             p_cluster_empresa=float(r.pvalues[0]), anos=len(med), p_t_medias_anuais=float(stats.ttest_1samp(med.values, 0).pvalue)))
    return pd.DataFrame(rows)

met_all, tes_all, best_all = [], [], []
for aval, ycol in [('y winsorizado (v10)', 'y'), ('y bruto', 'y_bruto')]:
    if ycol == 'y_bruto' and not os.path.isdir(os.path.join(ROOT, 'resultados_v10_y_bruto')):
        continue
    for t, nome in ALVOS.items():
        mt = metricas(prev[t], ycol).assign(Alvo=nome, Avaliacao=aval)
        simp = mt[mt['cod'].isin(SIMPLES)].sort_values('MAE_pool')
        ref = simp.iloc[0]['cod']
        rf = mt.set_index('cod').loc['RandomForest', 'MAE_pool']
        best_all.append(dict(Avaliacao=aval, Alvo=nome, Melhor_benchmark_simples=NOME[ref], MAE_benchmark=float(simp.iloc[0]['MAE_pool']),
                             MAE_RF=float(rf), Ganho_MAE_RF_sobre_benchmark_pct=100 * (1 - rf / simp.iloc[0]['MAE_pool'])))
        met_all.append(mt); tes_all.append(testes(prev[t], ycol, ref).assign(Alvo=nome, Avaliacao=aval))
met_all = pd.concat(met_all); tes_all = pd.concat(tes_all); best_all = pd.DataFrame(best_all)
met_all.drop(columns='cod').to_csv(os.path.join(OUT, 'metricas_benchmarks.csv'), index=False)
tes_all.to_csv(os.path.join(OUT, 'testes_vs_melhor_benchmark.csv'), index=False)
best_all.to_csv(os.path.join(OUT, 'melhor_benchmark_simples.csv'), index=False)
elapsed = time.time() - T0; log(f'fim {elapsed:.1f}s')

# ---------------------------------------------------------------- relatorio (a partir dos CSVs)
rd = lambda f: pd.read_csv(os.path.join(OUT, f))
c4 = lambda x: '–' if pd.isna(x) else f'{x:.4f}'.replace('.', ',')
pc = lambda x: '–' if pd.isna(x) else f'{x:.1f}%'.replace('.', ',')
pv = lambda x: '–' if pd.isna(x) else ('<0,001' if x < 0.001 else f'{x:.3f}'.replace('.', ','))
tab = lambda h, rows: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows) + '\n'
tv, mt, ts, bb, rg = rd('trava1_chaves_y.csv'), rd('metricas_benchmarks.csv'), rd('testes_vs_melhor_benchmark.csv'), rd('melhor_benchmark_simples.csv'), rd('regularizacao_por_rodada.csv')
L = ['# Benchmarks adicionais da v10 — reversão à média, lineares regularizados e mediana\n',
     f'Data: {time.strftime("%d/%m/%Y %H:%M")}. Mesmos dados, 9 rodadas (teste 2016–2024; previsões 2017–2025) e pré-processamento da v10 (blocos 1–5 do `pipeline_v10.py`, executados sem modificação). RF, XGBoost, LightGBM, OLS, Naïve e média histórica: previsões existentes de `resultados_v10/tabelas/previsoes_<alvo>.csv` (não retreinados).\n',
     f'**Trava 1 (rodadas, chaves firm+Ano e y idênticos às previsões da v10):** {"APROVADA" if tv.OK.all() else "REPROVADA"} — ' +
     '; '.join(f'{r.Alvo}: {r.n_previsoes_novo} previsões, {r.chaves_sem_par} chaves sem par, dif. máx. de y {r.dif_max_y:.1e}' for r in tv.itertuples()) + '.\n',
     '**Modelos novos:** R1 = OLS(constante + nível corrente do alvo: ROA, EBITDA/AT ou FCL/AT); R2 = OLS(constante + nível + variação corrente [ΔLL/AT de t; ΔEBITDA/AT de t; EBITDA/AT para FCL/AT] + prejuízo + nível×prejuízo); L1 Ridge, L2 Lasso, L3 Elastic Net (l1_ratio 0,5) e Q1 regressão na mediana (QuantileRegressor, penalização L1), com os 21 preditores e dummies de setor/segmento, sem VIF; regularização escolhida em grade logarítmica de 20 valores (1e-4 a 1e1) por validação com origem móvel dentro do treino (últimos 3 anos com ≥ 3 anos anteriores; 2 divisões na 1ª rodada), critério MAE. Valores escolhidos em `regularizacao_por_rodada.csv`.\n']
for aval in mt['Avaliacao'].unique():
    L.append(f'## Desempenho — avaliação contra {aval}\n')
    for nome in ALVOS.values():
        s = mt[(mt.Avaliacao == aval) & (mt.Alvo == nome)]
        L.append(f'### {nome}\n')
        L.append(tab(['Modelo', 'MAE pool', 'RMSE pool', 'Ganho MAE vs. Naïve', 'MAE (média rodadas)', 'dp MAE', 'RMSE (média rodadas)', 'R²oos (média rodadas)', 'Skill MAE (média rodadas)'],
                     [(r.Modelo, c4(r.MAE_pool), c4(r.RMSE_pool), pc(r.Ganho_MAE_vs_Naive_pct), c4(r.MAE_media_rodadas), c4(r.MAE_dp_rodadas), c4(r.RMSE_media_rodadas), c4(r.R2oos_media_rodadas), pc(r.Skill_MAE_media_rodadas_pct)) for r in s.itertuples()]))
    b = bb[bb.Avaliacao == aval]
    L.append(f'### Melhor benchmark simples (menor MAE pool entre Naïve, R1, R2, OLS, L1, L2, L3, Q1) — {aval}\n')
    L.append(tab(['Alvo', 'Melhor benchmark simples', 'MAE benchmark', 'MAE RF', 'Ganho de MAE do RF sobre o benchmark'],
                 [(r.Alvo, r.Melhor_benchmark_simples, c4(r.MAE_benchmark), c4(r.MAE_RF), pc(r.Ganho_MAE_RF_sobre_benchmark_pct)) for r in b.itertuples()]))
    s = ts[ts.Avaliacao == aval]
    L.append(f'### Testes contra o melhor benchmark simples — {aval}\n')
    L.append('Diferença média de perdas por observação (modelo − benchmark; negativo = modelo melhor). p (a): EP clusterizados por empresa; p (d): teste t sobre as 9 médias anuais (8 g.l.).\n')
    L.append(tab(['Alvo', 'Benchmark', 'Modelo', 'Perda', 'Dif. média', 'p (a) empresa', 'p (d) médias anuais'],
                 [(r.Alvo, r.Referencia, r.Modelo, r.Perda, f'{r.Dif_media:+.5f}'.replace('.', ','), pv(r.p_cluster_empresa), pv(r.p_t_medias_anuais)) for r in s.itertuples()]))
L.append(f'Tempo de execução: {elapsed:.1f} s.\n')
open(os.path.join(OUT, 'RESULTADOS_BENCHMARKS.md'), 'w', encoding='utf-8').write('\n'.join(L))
LOG.close()

# ---------------------------------------------------------------- console minimo
print('Trava 1: APROVADA')
for r in best_all.itertuples():
    print(f'[{r.Avaliacao}] {r.Alvo}: melhor benchmark simples = {r.Melhor_benchmark_simples}; ganho de MAE do RF sobre ele = {r.Ganho_MAE_RF_sobre_benchmark_pct:.1f}%')
