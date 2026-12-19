from pathlib import Path
import joblib
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# ----------------------------------------------------------------------
# ETAPA 1: CAMINHOS E CONFIGURAÇÃO
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_responsavel.pkl"
SPACY_MODEL = "pt_core_news_sm"

COL_TEXTO = "texto"
COL_ALVO = "responsável"

CSV_PATH = BASE_DIR / "dataset_chamados_com_responsavel.csv"
if not CSV_PATH.exists():
    candidatos = sorted(BASE_DIR.glob("dataset_chamados_com_responsavel*.csv"))
    if not candidatos:
        arquivos_csv = [p.name for p in BASE_DIR.glob("*.csv")]
        raise FileNotFoundError(
            f"Nenhum dataset correspondente encontrado em {BASE_DIR}. CSVs disponíveis: {arquivos_csv}"
        )
    CSV_PATH = candidatos[0]

# ----------------------------------------------------------------------
# ETAPA 2: CARREGAMENTO DO DATASET
# ----------------------------------------------------------------------
print(f"Carregando dataset de: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

for col in (COL_TEXTO, COL_ALVO):
    if col not in df.columns:
        raise ValueError(
            f"Coluna obrigatória '{col}' não encontrada. Colunas disponíveis: {list(df.columns)}"
        )

df = df.dropna(subset=[COL_TEXTO, COL_ALVO]).copy()
df[COL_TEXTO] = df[COL_TEXTO].astype(str).str.strip()
df[COL_ALVO] = df[COL_ALVO].astype(str).str.strip()
df = df[(df[COL_TEXTO] != "") & (df[COL_ALVO] != "")]

if len(df) < 5:
    raise ValueError("Dataset muito pequeno para treinar e avaliar o modelo.")

# ----------------------------------------------------------------------
# ETAPA 3: CARREGAMENTO DO MODELO SPACY
# ----------------------------------------------------------------------
print(f"Carregando modelo de linguagem '{SPACY_MODEL}'...")
nlp = spacy.load(SPACY_MODEL)

# ----------------------------------------------------------------------
# ETAPA 4: PRÉ-PROCESSAMENTO DE TEXTOS
# ----------------------------------------------------------------------
def preproc_batch(textos: list[str]) -> list[str]:
    """Lematiza, converte para minúsculas e remove pontuação usando nlp.pipe."""
    textos_limpos = []
    for doc in nlp.pipe(textos, batch_size=64):
        tokens = [
            token.lemma_.lower().strip()
            for token in doc
            if not token.is_punct and not token.is_space and token.lemma_.strip()
        ]
        textos_limpos.append(" ".join(tokens))
    return textos_limpos

print("Processando chamados...")
df["texto_preproc"] = preproc_batch(df[COL_TEXTO].tolist())
df = df[df["texto_preproc"].str.strip() != ""]

# ----------------------------------------------------------------------
# ETAPA 5: DIVISÃO EM TREINO E TESTE
# ----------------------------------------------------------------------
contagem_classes = df[COL_ALVO].value_counts()
pode_estratificar = (
    len(contagem_classes) >= 2
    and contagem_classes.min() >= 2
    and int(len(df) * 0.2) >= len(contagem_classes)
)

X_train, X_test, y_train, y_test = train_test_split(
    df["texto_preproc"],
    df[COL_ALVO],
    test_size=0.2,
    random_state=42,
    stratify=df[COL_ALVO] if pode_estratificar else None,
)

# ----------------------------------------------------------------------
# ETAPA 6: CRIAÇÃO E TREINAMENTO DO PIPELINE
# ----------------------------------------------------------------------
model_pipeline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    MultinomialNB(),
)

print("Treinando modelo de responsável...")
model_pipeline.fit(X_train, y_train)

# ----------------------------------------------------------------------
# ETAPA 7: AVALIAÇÃO DO MODELO
# ----------------------------------------------------------------------
print("\n--- Relatório de Classificação (Teste) ---")
predicoes = model_pipeline.predict(X_test)
print(classification_report(y_test, predicoes, zero_division=0))

# ----------------------------------------------------------------------
# ETAPA 8: SALVAMENTO DO MODELO TREINADO
# ----------------------------------------------------------------------
joblib.dump(model_pipeline, MODEL_PATH)
print(f"Modelo salvo com sucesso em: {MODEL_PATH}")
