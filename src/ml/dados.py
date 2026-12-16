import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

def limpar_string(s):
    if not isinstance(s, str):
        return s
    # Ajustes especificos conhecidos dos setores:
    s = re.sub(r'Energia El.*trica', 'Energia Eletrica', s)
    s = re.sub(r'Telecomunica.*es', 'Telecomunicacoes', s)
    s = re.sub(r'Constru.*o', 'Construcao', s)
    s = re.sub(r'Com.*rcio', 'Comercio', s)
    s = re.sub(r'Qu.*mica', 'Quimica', s)
    s = re.sub(r'Transporte Servi.*', 'Transporte e Servicos', s)
    s = re.sub(r'Veiculos e pe.*as', 'Veiculos e Pecas', s)
    s = re.sub(r'Eletroeletr.*nicos', 'Eletroeletronicos', s)
    s = re.sub(r'Petr.*leo e Gas', 'Petroleo e Gas', s)
    s = re.sub(r'Minera.*o', 'Mineracao', s)
    s = re.sub(r'M.*quinas Indust', 'Maquinas Industriais', s)
    s = re.sub(r'Minerais n.*o Met', 'Minerais nao Metalicos', s)
    s = re.sub(r'Situa.*o', 'Situacao', s)
    return s.strip()

def carregar_e_processar(caminho_excel: str) -> pd.DataFrame:
    """Carrega o Excel do Economatica e monta o painel limpo com as 12 features.

    O painel resultante tem UMA linha por empresa-ano: classes de acoes distintas
    (ON, PN, Unit) da mesma empresa compartilham os mesmos fundamentos e sao
    consolidadas para evitar pseudo-replicacao de observacoes.

    Nomenclatura das features segue as variaveis efetivamente disponiveis na base
    (AT, PL, LL, LB, EECX, EST, PC, DTB, EBITDA); nao ha Receita Liquida nem FCO,
    portanto os indicadores classicos que dependeriam delas nao sao calculados —
    ver ADR 0002.
    """
    df_wide = pd.read_excel(caminho_excel)

    # Normaliza nomes de colunas de metadados
    df_wide = df_wide.rename(columns=lambda x: 'Setor' if 'Setor' in x else ('Situacao' if 'Situa' in x else x))

    # Limpa strings ex-ante para garantir consistência no agrupamento e cruzamento
    df_wide['Nome'] = df_wide['Nome'].apply(limpar_string)
    df_wide['Setor'] = df_wide['Setor'].apply(limpar_string)

    # Identifica colunas de anos
    value_vars = [c for c in df_wide.columns if re.search(r'\d{4}$', c)]
    prefixes = ['AT', 'PL', 'LL', 'LB', 'EECX', 'EST', 'PC', 'DTB', 'EBITDA', 'P']

    # Deriva cada variavel para o formato longo
    dfs = []
    for p in prefixes:
        cols_p = [c for c in value_vars if c.startswith(p) and c[len(p):].isdigit()]
        if not cols_p:
            continue
        df_melt = df_wide.melt(
            id_vars=['Nome', 'Classe'],
            value_vars=cols_p,
            var_name='Ano',
            value_name=p
        )
        df_melt['Ano'] = df_melt['Ano'].apply(lambda x: int(x[len(p):]))
        dfs.append(df_melt)

    # Combina
    df_long = dfs[0]
    for other_df in dfs[1:]:
        df_long = pd.merge(df_long, other_df, on=['Nome', 'Classe', 'Ano'], how='outer')

    # Limpa dados numericos (substitui hifen por nan)
    df_long[prefixes] = df_long[prefixes].replace('-', np.nan).astype(float)

    # Consolida em UMA linha por empresa-ano: classes duplicadas do mesmo emissor
    # carregam fundamentos identicos; first() pega o primeiro valor nao nulo por coluna
    df_grouped = df_long.groupby(['Nome', 'Ano'], as_index=False).first()
    df_grouped = df_grouped.drop(columns=['Classe'])

    # Limpa e traz metadados (uma linha por empresa)
    meta = df_wide[['Nome', 'Setor', 'Situacao']].drop_duplicates('Nome')
    meta['Setor'] = meta['Setor'].apply(limpar_string)
    meta['Nome'] = meta['Nome'].apply(limpar_string)

    df_final = pd.merge(df_grouped, meta, on='Nome', how='left')

    # Exclui empresas do setor financeiro se existirem (Bancos, Fundos, Seguros)
    setores_financeiros = ['Bancos', 'Seguros', 'Fundos', 'Financeiras', 'Previdencia']
    df_final = df_final[~df_final['Setor'].isin(setores_financeiros)]

    # Ordena para calculos de painel
    df_final = df_final.sort_values(['Nome', 'Ano']).reset_index(drop=True)

    # Calculo das features por empresa
    g = df_final.groupby('Nome')

    df_final['LL_lag1'] = g['LL'].shift(1)
    df_final['LL_lead1'] = g['LL'].shift(-1)
    df_final['LB_lag1'] = g['LB'].shift(1)

    # 1. Rentabilidade
    df_final['ROA'] = df_final['LL'] / df_final['AT']
    df_final['ROE'] = df_final['LL'] / df_final['PL']
    # Lucro liquido sobre lucro bruto (proxy de conversao de margem; nao ha Receita na base)
    df_final['LL_LB'] = np.where(df_final['LB'] > 0, df_final['LL'] / df_final['LB'], np.nan)
    # EBITDA sobre ativo total (rentabilidade operacional do ativo)
    df_final['EBITDA_AT'] = df_final['EBITDA'] / df_final['AT']

    # 2. Liquidez e Eficiencia
    # Liquidez imediata: disponibilidades / passivo circulante
    df_final['LiquidezImediata'] = df_final['EECX'] / df_final['PC']
    # Lucro bruto sobre ativo total (proxy de eficiencia; nao ha Receita para giro classico)
    df_final['LB_AT'] = df_final['LB'] / df_final['AT']
    df_final['EstoqueAtivo'] = df_final['EST'] / df_final['AT']

    # 3. Estrutura de Capital e Endividamento
    df_final['EndivTotal'] = df_final['DTB'] / df_final['AT']
    df_final['DividaPL'] = df_final['DTB'] / df_final['PL']

    # 4. Caixa
    # Disponibilidades sobre ativo total (estoque de caixa; nao ha FCO na base)
    df_final['CaixaAtivo'] = df_final['EECX'] / df_final['AT']

    # 5. Crescimento
    # Variacao percentual do Lucro Bruto
    df_final['VarLB'] = (df_final['LB'] - df_final['LB_lag1']) / df_final['LB_lag1'].abs()
    # Variacao do Lucro Liquido corrente (defasada em relacao ao target)
    df_final['VarLL_Lag1'] = (df_final['LL'] - df_final['LL_lag1']) / df_final['LL_lag1'].abs()

    # Variavel Dependente (Target): Variacao do Lucro Liquido Futura
    df_final['VarLL_Futura'] = (df_final['LL_lead1'] - df_final['LL']) / df_final['LL'].abs()

    # Substitui inf por NaN nas taxas de crescimento
    rate_cols = ['VarLB', 'VarLL_Lag1', 'VarLL_Futura']
    for col in rate_cols:
        df_final[col] = df_final[col].replace([np.inf, -np.inf], np.nan)

    return df_final

def filtrar_e_limpar_nans(df: pd.DataFrame, features: list, target: str) -> pd.DataFrame:
    """Filtra as colunas uteis e descarta linhas com NaNs nas features ou target."""
    cols = ['Nome', 'Setor', 'Ano'] + features + [target]
    df_clean = df[cols].dropna().reset_index(drop=True)
    return df_clean

def ajustar_limites_winsor(df_train: pd.DataFrame, colunas: list, percentis: list = [0.05, 0.95], min_grupo: int = 30) -> dict:
    """Calcula limites de winsorizacao (quantis inferior/superior) NO TREINO, por setor.

    Setores com menos de min_grupo observacoes usam os limites globais do treino.
    Retorna {coluna: {'__global__': (lo, hi), setor: (lo, hi), ...}}.
    """
    p_lo, p_hi = percentis
    limites = {}
    for col in colunas:
        lim_col = {'__global__': (float(df_train[col].quantile(p_lo)), float(df_train[col].quantile(p_hi)))}
        for setor, grupo in df_train.groupby('Setor'):
            if len(grupo) >= min_grupo:
                lim_col[setor] = (float(grupo[col].quantile(p_lo)), float(grupo[col].quantile(p_hi)))
        limites[col] = lim_col
    return limites

def aplicar_winsorizacao(df: pd.DataFrame, limites: dict) -> pd.DataFrame:
    """Clipa as colunas aos limites ajustados no treino (setor sem limite proprio usa o global).

    Como os limites vem exclusivamente do treino, aplicar em validacao/teste nao
    introduz look-ahead bias.
    """
    df_out = df.copy()
    for col, lim_col in limites.items():
        glo = lim_col['__global__']
        lo = df_out['Setor'].map(lambda s: lim_col.get(s, glo)[0])
        hi = df_out['Setor'].map(lambda s: lim_col.get(s, glo)[1])
        df_out[col] = df_out[col].clip(lower=lo, upper=hi)
    return df_out

def ajustar_limites_iqr(df_train: pd.DataFrame, colunas: list, factor: float = 1.5) -> dict:
    """Calcula limites IQR (Q1 - factor*IQR, Q3 + factor*IQR) NO TREINO para cada coluna.

    Retorna {coluna: (lower_bound, upper_bound)}.
    """
    limites = {}
    for col in colunas:
        q1 = float(df_train[col].quantile(0.25))
        q3 = float(df_train[col].quantile(0.75))
        iqr = q3 - q1
        limites[col] = (q1 - factor * iqr, q3 + factor * iqr)
    return limites

def remover_outliers_iqr(df: pd.DataFrame, limites_iqr: dict, colunas: list) -> pd.DataFrame:
    """Remove observacoes que possuem valores alem dos limites IQR de qualquer coluna em colunas."""
    mask = pd.Series(True, index=df.index)
    for col in colunas:
        if col in limites_iqr:
            lo, hi = limites_iqr[col]
            mask = mask & (df[col] >= lo) & (df[col] <= hi)
    return df[mask].reset_index(drop=True)

def escalar_features(df_train: pd.DataFrame, df_test: pd.DataFrame, features: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica RobustScaler ajustado no treino e transformado no teste (evita look-ahead bias)."""
    scaler = RobustScaler()
    train_scaled = df_train.copy()
    test_scaled = df_test.copy()

    train_scaled[features] = scaler.fit_transform(df_train[features])
    test_scaled[features] = scaler.transform(df_test[features])

    return train_scaled, test_scaled
