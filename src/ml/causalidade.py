import dowhy
from dowhy import CausalModel
import pandas as pd
import numpy as np
import warnings

# Silencia avisos irritantes do DoWhy/pandas
warnings.filterwarnings('ignore')

def rodar_inferencia_causal(df: pd.DataFrame, treatment: str, outcome: str, confounders: list, random_seed: int = 42) -> dict:
    """Executa a inferencia causal via DoWhy (Modelar, Identificar, Estimar, Refutar)."""
    # Garante que as colunas sejam float e nao contenham NaNs
    cols_to_use = [treatment, outcome] + list(confounders)
    data = df[cols_to_use].dropna().copy()
    
    # 1. Modelar (Causal Graph)
    model = CausalModel(
        data=data,
        treatment=treatment,
        outcome=outcome,
        common_causes=confounders,
        proceed_when_unidentified=True
    )
    
    # 2. Identificar
    identified_estimand = model.identify_effect()
    
    # 3. Estimar (Regressao Linear com ajuste de confounders)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
        test_significance=True
    )

    # Extrai Intervalo de Confianca 95% do ATE
    try:
        ci = estimate.get_confidence_intervals()
        ic_inf = float(ci[0][0])
        ic_sup = float(ci[0][1])
    except Exception:
        ic_inf = np.nan
        ic_sup = np.nan
    
    # 4. Refutar com random_state fixo para reprodutibilidade
    refutacao_placebo = None
    refutacao_random = None
    
    try:
        # Refutacao 1: Placebo Treatment (substitui o tratamento por ruido aleatorio)
        ref1 = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
            random_state=random_seed
        )
        refutacao_placebo = ref1.refutation_result['p_value']
    except Exception as e:
        print(f"Erro na refutacao placebo: {e}")
        refutacao_placebo = np.nan
        
    try:
        # Refutacao 2: Add Random Common Cause (adiciona um confounder de ruido)
        ref2 = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause",
            random_state=random_seed
        )
        refutacao_random = ref2.refutation_result.get('p_value', np.nan)
    except Exception as e:
        print(f"Erro na refutacao de causa comum aleatoria: {e}")
        refutacao_random = np.nan
        
    return {
        'treatment': treatment,
        'outcome': outcome,
        'causal_effect': float(estimate.value),
        'ic95_inferior': ic_inf,
        'ic95_superior': ic_sup,
        'refutacao_placebo_p_value': float(refutacao_placebo) if refutacao_placebo is not None else np.nan,
        'refutacao_random_p_value': float(refutacao_random) if refutacao_random is not None else np.nan
    }
