from pathlib import Path
import joblib
import spacy
import streamlit as st

# Configuração da Página
st.set_page_config(page_title="Triagem de suporte", page_icon="")

BASE_DIR = Path(__file__).resolve().parent
MODEL_RESPONSAVEL_PATH = BASE_DIR / "modelo_responsavel.pkl"
MODEL_TRIAGEM_PATH = BASE_DIR / "modelo_triagem.pkl"
SPACY_MODEL = "pt_core_news_sm"


# --- Carregamento de recursos cacheado ---
@st.cache_resource
def carregar_modelo_responsavel():
    if not MODEL_RESPONSAVEL_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo '{MODEL_RESPONSAVEL_PATH}' não encontrado. Execute o script model-responsavel.py primeiro."
        )
    return joblib.load(MODEL_RESPONSAVEL_PATH)


@st.cache_resource
def carregar_modelo_triagem():
    if MODEL_TRIAGEM_PATH.exists():
        return joblib.load(MODEL_TRIAGEM_PATH)
    return None


@st.cache_resource
def carregar_nlp():
    return spacy.load(SPACY_MODEL)


try:
    modelo_responsavel = carregar_modelo_responsavel()
    modelo_triagem = carregar_modelo_triagem()
    nlp = carregar_nlp()
except Exception as e:
    st.error(f"Erro ao carregar os recursos: {e}")
    st.stop()


def prever_categoria(texto_limpo: str, texto_original: str) -> str:
    if modelo_triagem is not None:
        return str(modelo_triagem.predict([texto_limpo])[0])

    # Fallback simples caso modelo_triagem.pkl ainda não exista
    base = f"{texto_limpo} {texto_original.lower()}"
    if any(p in base for p in ["computador", "pc", "notebook", "teclado", "rato", "mouse", "tela", "monitor", "impressora", "hardware"]):
        return "Hardware"
    if any(p in base for p in ["senha", "acesso", "login", "permissão", "permissao", "rede", "wi-fi", "wifi", "vpn", "conta"]):
        return "Acesso"
    if any(p in base for p in ["servidor", "aws", "nuvem", "cloud", "banco de dados", "infra", "queda", "latência", "latencia"]):
        return "Infraestrutura"
    return "Software"


# --- Lógica de Processamento ---
def analisar_chamado(texto_usuario: str):
    doc = nlp(texto_usuario)

    entidades = [(ent.text, ent.label_) for ent in doc.ents]

    texto_limpo = " ".join(
        [
            token.lemma_.lower().strip()
            for token in doc
            if not token.is_punct and not token.is_space and token.lemma_.strip()
        ]
    )

    categoria_predita = prever_categoria(texto_limpo, texto_usuario)

    responsavel_predito = modelo_responsavel.predict([texto_limpo])[0]
    confianca_resp = None
    if hasattr(modelo_responsavel, "predict_proba"):
        probs_resp = modelo_responsavel.predict_proba([texto_limpo])[0]
        confianca_resp = max(probs_resp) * 100

    return categoria_predita, responsavel_predito, confianca_resp, entidades


# --- Interface Gráfica (Chat) ---
st.title("Triagem de suporte")
st.markdown("Descreva o problema em poucas palavras.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ex: O servidor AWS parou de responder..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        categoria, responsavel, confianca_resp, ents = analisar_chamado(prompt)

        linhas_resposta = [
            "**Análise do Chamado:**",
            f"- **Categoria:** `{categoria}`",
            f"- **Profissional responsável:** `{responsavel}`",
        ]
        if confianca_resp is not None:
            linhas_resposta.append(f"- **Confiança:** `{confianca_resp:.2f}%`")

        resposta_md = "\n".join(linhas_resposta)

        if ents:
            resposta_md += "\n\n**Entidades Detectadas:**"
            for ent_texto, ent_label in ents:
                resposta_md += f"\n- *{ent_texto}* ({ent_label})"

        acoes = {
            "Infraestrutura": "Encaminhando para equipe N2 - SysAdmin.",
            "Acesso": "Verificando logs de autenticação e acesso.",
            "Hardware": "Abrindo ordem de serviço para suporte de campo.",
            "Software": "Verificando aplicação e disponibilidade de licenças.",
        }
        acao_texto = acoes.get(categoria, "Triagem manual necessária.")
        resposta_md += f"\n\n{acao_texto} Chamado direcionado para `{responsavel}`."
    except Exception as e:
        resposta_md = f"Erro ao analisar o chamado: {e}"

    with st.chat_message("assistant"):
        st.markdown(resposta_md)
    st.session_state.messages.append({"role": "assistant", "content": resposta_md})
    