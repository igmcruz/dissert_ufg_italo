import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
et = ['1. Economatica\n1.419 tickers, 2010–2025', '2. Painel empresa-ano\n(CNPJ; classes de ações consolidadas)', '3. Filtros\nnão financeiras; AT ≥ R$ 10 mi;\ndefasagens disponíveis',
      '4. Variáveis\n21 preditores em t;\n3 alvos em t+1 escalados por AT_t', '5. Janela expansiva\n9 rodadas (previsões 2017–2025);\nwinsorização e mediana no treino', '6. Modelos\nNaïve · Média histórica · OLS\nRandom Forest · XGBoost · LightGBM',
      '7. QP1 – Desempenho\nMAE, RMSE, R²oos, skill; testes de perdas;\ncondições de fronteira; sensibilidade', '8. QP2 – Explicação das previsões\nSHAP fora da amostra;\nestabilidade dos rankings', '9. QP3 – Causalidade exploratória\nDoWhy: DAG, backdoor,\ntestes de refutação']
fig, ax = plt.subplots(figsize=(12, 6.2)); ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.axis('off')
pos = [(0.5 + (i % 3) if (i // 3) % 2 == 0 else 2.5 - (i % 3), 2.5 - i // 3) for i in range(9)]
for i, ((x, y), e) in enumerate(zip(pos, et)):
    ax.text(x, y, e, ha='center', va='center', fontsize=9, bbox=dict(boxstyle='round,pad=0.6', fc='#e8f0fa' if i < 6 else '#fdebd3', ec='#335', lw=1.2))
for i in range(8):
    (x1, y1), (x2, y2) = pos[i], pos[i + 1]
    if y1 == y2: ax.annotate('', xy=(x2 - 0.36 * (1 if x2 > x1 else -1), y2), xytext=(x1 + 0.36 * (1 if x2 > x1 else -1), y1), arrowprops=dict(arrowstyle='-|>', color='#335', lw=1.3))
    else: ax.annotate('', xy=(x2, y2 + 0.27), xytext=(x1, y1 - 0.27), arrowprops=dict(arrowstyle='-|>', color='#335', lw=1.3))
plt.savefig(sys.argv[1], dpi=200, bbox_inches='tight')
