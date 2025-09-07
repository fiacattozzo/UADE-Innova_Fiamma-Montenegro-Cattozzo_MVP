import streamlit as st
from utils.pipeline import load_any, summarize, easy_read, keywords_top, build_glossary
import base64, os, glob, tempfile
import matplotlib.pyplot as plt
import networkx as nx

# ================== Config ==================
st.set_page_config(page_title="Aula Multimodal UADE — MVP", layout="wide")

# ================== Fuentes (OpenDyslexic) ==================
def load_opendyslexic_css():
    """
    Embebe OpenDyslexic desde ./fonts o ./utils/fonts.
    Soporta .ttf, .otf, .woff, .woff2.
    Devuelve (css, cantidad_de_fuentes_encontradas).
    """
    candidates = []
    for base in ["fonts", os.path.join("utils", "fonts")]:
        candidates += glob.glob(os.path.join(base, "OpenDyslexic*.ttf"))
        candidates += glob.glob(os.path.join(base, "OpenDyslexic*.otf"))
        candidates += glob.glob(os.path.join(base, "OpenDyslexic*.woff"))
        candidates += glob.glob(os.path.join(base, "OpenDyslexic*.woff2"))
        candidates += glob.glob(os.path.join(base, "opendyslexic*.ttf"))
        candidates += glob.glob(os.path.join(base, "opendyslexic*.otf"))
        candidates += glob.glob(os.path.join(base, "opendyslexic*.woff"))
        candidates += glob.glob(os.path.join(base, "opendyslexic*.woff2"))

    if not candidates:
        return "", 0

    srcs = []
    for path in candidates:
        try:
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = os.path.splitext(path)[1].lower()
            if ext == ".ttf":
                mime, fmt = "ttf", "truetype"
            elif ext == ".otf":
                mime, fmt = "otf", "opentype"
            elif ext == ".woff":
                mime, fmt = "woff", "woff"
            else:  # .woff2
                mime, fmt = "woff2", "woff2"
            srcs.append(f"url(data:font/{mime};base64,{b64}) format('{fmt}')")
        except Exception:
            pass

    if not srcs:
        return "", 0

    css = f"""
    <style>
      @font-face {{
        font-family: 'OpenDyslexicLocal';
        src: {", ".join(srcs)};
        font-weight: normal;
        font-style: normal;
        font-display: swap;
      }}
      html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
      .stMarkdown, .stText, .easy-read, .easy-read * {{
        font-family: 'OpenDyslexicLocal', Arial, sans-serif !important;
        letter-spacing: 0.04em;
        line-height: 1.6;
      }}
    </style>
    """
    return css, len(srcs)

# ================== Helpers UI ==================
def inject_css(dislexia=False):
    # estilos base
    st.markdown("""
    <style>
      .easy-read p{font-size:1.05rem;}
    </style>
    """, unsafe_allow_html=True)

    if not dislexia:
        return

    css, nfaces = load_opendyslexic_css()
    if nfaces == 0:
        st.warning("No encontré fuentes OpenDyslexic en ./fonts ni ./utils/fonts.")
        return

    # CSS agresivo: aplica a app, sidebar y *todos* sus descendientes
    st.markdown(css, unsafe_allow_html=True)
    st.markdown("""
    <style>
      :root{
        --dyslexic-stack:'OpenDyslexicLocal', Arial, sans-serif;
      }
      /* app y todo lo interno */
      [data-testid="stAppViewContainer"],
      [data-testid="stAppViewContainer"] *{
        font-family: var(--dyslexic-stack) !important;
        letter-spacing: .04em !important;
        line-height: 1.6 !important;
      }
      /* sidebar */
      [data-testid="stSidebar"],
      [data-testid="stSidebar"] *{
        font-family: var(--dyslexic-stack) !important;
        letter-spacing: .04em !important;
        line-height: 1.6 !important;
      }
      /* elementos típicos */
      h1,h2,h3,h4,h5,h6,p,span,li,ul,ol,div,label,button,
      input,textarea,select,option,table,th,td{
        font-family: var(--dyslexic-stack) !important;
      }
      /* widgets de streamlit más específicos */
      .stTextInput input,
      .stTextArea textarea,
      .stSelectbox div[data-baseweb="select"] * ,
      .stMultiSelect div[data-baseweb="select"] * ,
      .stRadio > label, .stCheckbox > label, .stButton button{
        font-family: var(--dyslexic-stack) !important;
      }
      /* bloques de markdown “easy-read” */
      .easy-read, .easy-read *{
        font-family: var(--dyslexic-stack) !important;
        letter-spacing:.04em !important;
        line-height:1.6 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    # pequeña vista previa para confirmar
    st.caption("Tipografía OpenDyslexic aplicada.")
    st.markdown('<div class="easy-read"><p><em>Vista previa:</em> Esta línea usa OpenDyslexic.</p></div>', unsafe_allow_html=True)

def show_concept_map(text_blocks):
    terms = keywords_top([b["text"] for b in text_blocks], k=10)
    if not terms:
        st.info("No se detectaron términos clave suficientes para el mapa conceptual.")
        return
    G = nx.Graph()
    for t in terms:
        G.add_node(t)
    for b in text_blocks:
        present = [t for t in terms if t.lower() in b["text"].lower()]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                if G.has_edge(present[i], present[j]):
                    G[present[i]][present[j]]["weight"] += 1
                else:
                    G.add_edge(present[i], present[j], weight=1)
    pos = nx.spring_layout(G, seed=3)
    weights = [1 + G[u][v]["weight"] * 0.5 for u, v in G.edges()]
    fig, ax = plt.subplots(figsize=(6, 4))
    nx.draw_networkx(
        G, pos, with_labels=True,
        node_color="#d7ebff", edge_color="#a0bcd3",
        font_size=8, width=weights, ax=ax
    )
    ax.axis("off")
    st.pyplot(fig)

# ================== TTS (voces SAPI5 + velocidad) ==================
def list_tts_voices():
    import pyttsx3
    e = pyttsx3.init("sapi5")
    voices = e.getProperty("voices")
    return sorted([(v.name, v.id) for v in voices], key=lambda x: x[0].lower())

def tts_to_wav(text, voice_id=None, rate=170) -> bytes:
    import pyttsx3
    engine = pyttsx3.init("sapi5")
    engine.setProperty("rate", int(rate))

    if voice_id:
        engine.setProperty("voice", voice_id)
    else:
        # intento automático de español (Helena/es-ES)
        for vname, vid in list_tts_voices():
            low = (vname or "").lower() + " " + (vid or "").lower()
            if "helena" in low or "spanish" in low or "es-es" in low or "es_es" in low:
                engine.setProperty("voice", vid)
                break

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
        path = tf.name
    engine.save_to_file(text, path)
    engine.runAndWait()
    with open(path, "rb") as f:
        return f.read()

def simple_quiz(block_text: str, terms: list):
    st.subheader("Micro-quiz")
    if not terms:
        st.info("No hay términos destacados en este bloque.")
        return
    correct = terms[0]
    options = list(dict.fromkeys(terms[:4]))
    sel = st.radio(
        "¿Qué término aparece en este bloque?",
        options,
        index=0,
        key=f"sel_{hash(block_text)%9999}",
    )
    if st.button("Responder", key=f"q_{hash(block_text)%9999}"):
        st.success("✅ ¡Bien!") if sel == correct else st.error(f"❌ Era: {correct}")

# ================== Sidebar ==================
st.sidebar.title("Aula Multimodal UADE (MVP)")
file = st.sidebar.file_uploader(
    "Subí TXT/PDF/WAV/MP3/MP4/MOV", type=["txt", "pdf", "wav", "mp3", "mp4", "mov"]
)
kind = st.sidebar.selectbox("Tipo de archivo", ["txt", "pdf", "audio", "video"])
mode = st.sidebar.radio("Modo VARK", ["Visual", "Auditivo", "Lector/Escritor", "Kinestésico"])
profile = st.sidebar.radio("Perfil", ["TEA", "TDAH", "Dislexia", "(sin perfil)"])

# Tipografía amigable
dislexia_css = st.sidebar.checkbox("Tipografía amigable (Dislexia)", value=(profile == "Dislexia"))

# Selector de voz TTS + velocidad
try:
    voice_options = list_tts_voices()
    voice_names = [n for n, _ in voice_options]
    default_index = next((i for i, (n, _) in enumerate(voice_options) if "Helena" in n), 0)
    selected_voice_name = st.sidebar.selectbox("Voz TTS", voice_names, index=default_index)
    selected_voice_id = dict(voice_options)[selected_voice_name]
except Exception:
    selected_voice_id = None

voice_rate = st.sidebar.slider("Velocidad de voz", min_value=100, max_value=250, value=170, step=10)

if st.sidebar.button("Procesar") and file is not None:
    with st.spinner("Procesando…"):
        full_text, segments = load_any(kind, file.read())
        st.session_state["full_text"] = full_text
        st.session_state["segments"] = segments

# ================== Main ==================
inject_css(dislexia=dislexia_css)
st.title("Aula Multimodal UADE — MVP")
st.caption("Personalización por VARK + TEA/TDAH/Dislexia (student-first)")

if "segments" not in st.session_state:
    st.info("Subí un archivo y tocá **Procesar** en la barra lateral.")
    st.stop()

wrap_cls_start = '<div class="dyslexic">' if dislexia_css else '<div>'
wrap_cls_end = "</div>"

segments = st.session_state["segments"]
full_text = st.session_state["full_text"]

if profile == "TEA":
    st.markdown("**Anticipador:** 1) Resumen  2) Vista VARK  3) Actividad/controles")

with st.container():
    st.markdown(wrap_cls_start, unsafe_allow_html=True)

    for i, seg in enumerate(segments[:8]):  # demo: primeros 8 bloques
        with st.expander(
            f"Bloque {i+1} "
            + (f"[{seg['t0']:.0f}s–{seg['t1']:.0f}s]" if seg["t0"] else "")
        ):
            text = seg["text"]
            c1, c2 = st.columns([2, 1])

            with c1:
                resum = summarize(text)
                easy = easy_read(resum)
                st.markdown("**Resumen**")
                st.write(resum)
                st.markdown("**Lectura fácil**")
                st.markdown(f'<div class="easy-read"><p>{easy}</p></div>', unsafe_allow_html=True)

            with c2:
                terms = keywords_top([text], k=5)
                glos = build_glossary(text, terms)
                st.markdown("**Términos clave**")
                if terms:
                    for t in terms: st.write(f"- {t}")
                else:
                    st.caption("—")
                st.markdown("**Glosario**")
                if glos:
                    for t, d in glos.items(): st.write(f"**{t}**: {d}")
                else:
                    st.caption("—")

            # Vista VARK
            if mode == "Visual":
                st.markdown("---")
                st.subheader("Mapa conceptual (global)")
                if i == 0:
                    show_concept_map(segments)
            elif mode == "Auditivo":
                st.markdown("---")
                st.subheader("Narración del resumen")
                audio_bytes = tts_to_wav(easy, voice_id=selected_voice_id, rate=voice_rate)
                st.audio(audio_bytes, format="audio/wav")
            elif mode == "Lector/Escritor":
                st.markdown("---")
                st.subheader("Descargar lectura fácil")
                st.download_button(
                    "Descargar TXT",
                    data=easy.encode("utf-8"),
                    file_name=f"bloque_{i+1}_lectura_facil.txt",
                )
            elif mode == "Kinestésico":
                st.markdown("---")
                simple_quiz(text, terms)

            # Capas de perfil
            if profile == "TDAH":
                st.info("⏱ Sugerencia: tomá 20–30s de pausa antes del próximo bloque.")
            if profile == "Dislexia":
                st.caption("Tipografía/espaciado amigable activado.")

    st.markdown(wrap_cls_end, unsafe_allow_html=True)

st.success("Listo. Probá cambiar de **Modo VARK**, **Perfil**, **Voz** o **Velocidad** sin reprocesar.")
