# [A02] Machine Learning - Treinamento do modelo de churn
# Treina o modelo e salva em modelo_churn_v1.pkl para a auditoria

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("churn_data.csv")
X = df.drop(columns=["cancelou"])
y = df["cancelou"]

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_treino, y_treino)

# pickle salva o modelo treinado em arquivo, para ser carregado depois
with open("modelo_churn_v1.pkl", "wb") as arquivo:
    pickle.dump(modelo, arquivo)

print("Modelo salvo em modelo_churn_v1.pkl")
