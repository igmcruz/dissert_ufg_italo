import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import pandas as pd
import numpy as np

def gerar_shap_analise(model, X: pd.DataFrame, output_img_path: str) -> np.ndarray:
    """Gera o summary plot do SHAP e salva no caminho indicado."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_vals_to_plot = shap_values[0] if len(shap_values) > 0 else shap_values
    else:
        shap_vals_to_plot = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals_to_plot, X, show=False)
    plt.tight_layout()
    plt.savefig(output_img_path, dpi=300)
    plt.close()

    return shap_vals_to_plot
