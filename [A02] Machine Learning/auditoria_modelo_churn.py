# [A02] Machine Learning - Avaliação de modelos
# Auditoria do modelo de churn (cancelamento de clientes)
#
# O que este código faz:
# 1. Treina um modelo de classificação para prever cancelamento
# 2. Avalia o modelo além da acurácia (classification_report e roc_auc_score)
# 3. Testa a estabilidade com validação cruzada estratificada (5 divisões)
# 4. Gera a matriz de confusão em gráfico de calor (matriz_auditoria.png)
# 5. Bônus: testa baixar o threshold de decisão de 0.50 para 0.35

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# ------------------------------------------------------------------
# 1. Carregar os dados
# ------------------------------------------------------------------
# churn_data.csv tem 3.000 clientes e a coluna "cancelou" (0 = ficou, 1 = cancelou)
df = pd.read_csv("churn_data.csv")

print("Tamanho da base:", df.shape)
print("Proporção de cancelamentos:")
print(df["cancelou"].value_counts(normalize=True))

# X são as variáveis que o modelo usa para prever (features)
# y é o que queremos prever (target): cancelou ou não
X = df.drop(columns=["cancelou"])
y = df["cancelou"]

# ------------------------------------------------------------------
# 2. Separar treino e teste
# ------------------------------------------------------------------
# train_test_split separa a base em treino (80%) e teste (20%).
# stratify=y mantém a mesma proporção de cancelamentos nos dois conjuntos.
# random_state=42 fixa a divisão, para o resultado ser sempre o mesmo.
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------------------------------------------------------
# 3. Treinar o modelo
# ------------------------------------------------------------------
# RandomForestClassifier é um conjunto de árvores de decisão.
# Cada árvore vota, e a maioria decide a previsão final.
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_treino, y_treino)

# predict() devolve a classe prevista (0 ou 1) usando o corte padrão de 50%
y_previsto = modelo.predict(X_teste)

# predict_proba() devolve a probabilidade de cada classe.
# [:, 1] pega só a probabilidade de cancelar (classe 1)
y_probabilidade = modelo.predict_proba(X_teste)[:, 1]

# ------------------------------------------------------------------
# 4. Olhando além da acurácia
# ------------------------------------------------------------------
# classification_report mostra precisão, recall e F1 de cada classe.
# Recall da classe 1 = de todos que cancelaram, quantos o modelo pegou.
print("\n=== Relatório de classificação (threshold 0.50) ===")
print(classification_report(y_teste, y_previsto, target_names=["ficou", "cancelou"]))

# roc_auc_score mede a capacidade do modelo de separar quem cancela de quem fica.
# Vai de 0.5 (chute) até 1.0 (perfeito). Usa as probabilidades, não as classes.
auc = roc_auc_score(y_teste, y_probabilidade)
print(f"ROC AUC: {auc:.3f}")

# ------------------------------------------------------------------
# 5. Validação cruzada estratificada (5 divisões)
# ------------------------------------------------------------------
# StratifiedKFold divide a base em 5 partes mantendo a proporção de cancelamentos.
# cross_val_score treina e testa o modelo 5 vezes, uma em cada parte.
# Assim a gente sabe se o desempenho foi sorte de uma divisão só ou é estável.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultados = cross_val_score(modelo, X, y, cv=cv, scoring="roc_auc")

print("\n=== Validação cruzada (ROC AUC) ===")
print("Resultados das 5 rodadas:", resultados.round(3))
print(f"Média: {resultados.mean():.3f}")
print(f"Desvio padrão: {resultados.std():.3f}")

# ------------------------------------------------------------------
# 6. Matriz de confusão em gráfico de calor
# ------------------------------------------------------------------
# confusion_matrix compara o real com o previsto:
# [[verdadeiros negativos, falsos positivos],
#  [falsos negativos,     verdadeiros positivos]]
# Falso negativo aqui é o pior erro: cliente cancelou e o modelo não avisou.
matriz = confusion_matrix(y_teste, y_previsto)
print("\n=== Matriz de confusão ===")
print(matriz)
print(f"Falsos negativos (cancelaram e passaram batido): {matriz[1][0]}")

plt.figure(figsize=(6, 5))
# sns.heatmap desenha a matriz como mapa de calor.
# annot=True escreve os números dentro das células, fmt="d" = número inteiro.
sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["ficou", "cancelou"],
    yticklabels=["ficou", "cancelou"],
)
plt.title("Matriz de Confusão - Modelo de Churn")
plt.xlabel("Previsto pelo modelo")
plt.ylabel("Real")
plt.tight_layout()
plt.savefig("matriz_auditoria.png")
print("Imagem salva: matriz_auditoria.png")

# ------------------------------------------------------------------
# 7. Bônus: baixar o threshold de 0.50 para 0.35
# ------------------------------------------------------------------
# Com o corte em 35%, o modelo marca como "vai cancelar" quem tem
# probabilidade acima de 0.35. Isso pega mais cancelamentos (recall sobe),
# mas também gera mais alarmes falsos (precisão cai).
y_previsto_035 = (y_probabilidade >= 0.35).astype(int)

print("\n=== Relatório de classificação (threshold 0.35) ===")
print(classification_report(y_teste, y_previsto_035, target_names=["ficou", "cancelou"]))

matriz_035 = confusion_matrix(y_teste, y_previsto_035)
print(f"Falsos negativos com threshold 0.35: {matriz_035[1][0]}")
print(f"Falsos positivos com threshold 0.35: {matriz_035[0][1]}")
