# utils/pipeline.py
# -*- coding: utf-8 -*-
import re
import tempfile
from typing import List, Dict, Any, Tuple, Union

from PyPDF2 import PdfReader

# ---------- VIDEO opcional (moviepy + ffmpeg) ----------
MOVIEPY_AVAILABLE = True
try:
    import moviepy.editor as mp  # alias mp
except Exception as e:
    MOVIEPY_AVAILABLE = False
    _MOVIEPY_ERR = e  # por si hay que debuguear

# ---------- ASR y NLP ----------
import whisper
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline as hf_pipeline


# ===================== Lectura de archivos =====================
def read_txt(file_bytes: bytes) -> str:
    """Leer archivo de texto plano."""
    return file_bytes.decode("utf-8", errors="ignore")


def read_pdf(file_bytes: bytes) -> str:
    """Extraer texto de PDF (sin OCR)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        reader = PdfReader(tmp.name)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_audio_from_video(video_bytes: bytes) -> str:
    """
    Extrae audio WAV PCM 16 kHz desde un video MP4/MOV.
    Requiere moviepy + ffmpeg. Devuelve ruta temporal al WAV.
    """
    if not MOVIEPY_AVAILABLE:
        raise ImportError(
            "Video desactivado: instalá moviepy + imageio-ffmpeg.\n"
            "Comando:  python -m pip install moviepy imageio-ffmpeg"
        )
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as vf:
        vf.write(video_bytes)
        vf.flush()
        wav_path = vf.name.replace(".mp4", ".wav")
        clip = mp.VideoFileClip(vf.name)
        clip.audio.write_audiofile(
            wav_path, fps=16000, nbytes=2, codec="pcm_s16le"
        )
        clip.close()
    return wav_path


def write_temp_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Guardar audio temporalmente y devolver su ruta."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as af:
        af.write(audio_bytes)
        af.flush()
        return af.name


# ===================== Transcripción (Whisper) =====================
def transcribe_audio(path_or_bytes: Union[str, bytes]) -> List[Dict[str, Any]]:
    """
    Transcribe audio a texto en español con timestamps por segmento.
    Devuelve: [{'t0': float, 't1': float, 'text': str}, ...]
    """
    model = whisper.load_model("base")  # 'small' si querés más calidad
    audio_path = path_or_bytes if isinstance(path_or_bytes, str) else write_temp_audio(path_or_bytes)
    result = model.transcribe(audio_path, task="transcribe", language="es", word_timestamps=False)
    segments = []
    for s in result.get("segments", []):
        segments.append({"t0": s["start"], "t1": s["end"], "text": s["text"].strip()})
    return segments


def split_blocks(text: str, max_chars: int = 900) -> List[str]:
    """
    Dividir texto largo en bloques cortos (≈30–60s).
    """
    sents = re.split(r"(?<=[\.\!\?])\s+", text)
    blocks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) < max_chars:
            cur += (" " if cur else "") + s
        else:
            if cur:
                blocks.append(cur)
            cur = s
    if cur:
        blocks.append(cur)
    return blocks


# ===================== NLP (resumen, lectura fácil, keywords, glosario) =====================
# Resumen en español (modelo multilingüe entrenado en XLSum)
try:
    _summarizer = hf_pipeline(
        "summarization",
        model="csebuetnlp/mT5_multilingual_XLSum"
    )
except Exception:
    _summarizer = None  # fallback abajo


def summarize(text: str) -> str:
    """
    Resumen en español usando mT5 XLSum (multilingüe).
    Si el texto es muy corto devuelve tal cual.
    """
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) < 120:
        return text  # no vale la pena resumir

    sample = text[:1500]
    try:
        if _summarizer is None:
            raise RuntimeError("summarizer not available")
        out = _summarizer(sample, max_length=160, min_length=60, do_sample=False)
        s = out[0]["summary_text"].strip()
    except Exception:
        # fallback simple: recorte seguro
        s = sample[:500]
    # guardarraíl de símbolos
    s = s.replace("’", "'").replace("`", "'")
    return s


def easy_read(text: str, max_palabras: int = 22) -> str:
    """
    'Lectura fácil' en español (reglas simples, sin modelos):
    - Sustituye términos frecuentes por equivalentes más simples.
    - Divide oraciones largas en frases más cortas.
    - Devuelve viñetas unidas con <br> para que se vea bien en Streamlit.
    """
    if not text:
        return ""

    # 1) Normalización básica
    t = (text.replace("\n", " ").replace("  ", " ").strip())

    # 2) Diccionario de simplificaciones
    reemplazos = {
        "adicionalmente": "además",
        "en consecuencia": "por eso",
        "no obstante": "pero",
        "sin embargo": "pero",
        "a fin de": "para",
        "debido a": "por",
        "por consiguiente": "por eso",
        "con el objetivo de": "para",
        "en relación a": "sobre",
        "implementación": "uso",
        "metodología": "método",
        "adquirir": "obtener",
        "finalizar": "terminar",
        "inicializar": "empezar",
        "adquisición": "obtención",
        "consecuentemente": "por eso",
        "respecto a": "sobre",
        "posteriormente": "después",
        "previamente": "antes",
    }
    for k, v in reemplazos.items():
        t = re.sub(rf"\b{k}\b", v, t, flags=re.IGNORECASE)

    # 3) Partimos en oraciones y a su vez troceamos oraciones muy largas
    oraciones = re.split(r"(?<=[\.\?\!])\s+", t)
    frases: List[str] = []
    for ori in oraciones:
        s = ori.strip()
        if not s:
            continue

        if len(s.split()) > max_palabras:
            # partir por comas si es muy larga
            trozos = re.split(r"\s*,\s*", s)
            actual, contar = [], 0
            for trozo in trozos:
                palabras = trozo.split()
                if contar + len(palabras) > max_palabras and actual:
                    frases.append(" ".join(actual).strip())
                    actual, contar = [], 0
                actual += palabras
                contar += len(palabras)
            if actual:
                frases.append(" ".join(actual).strip())
        else:
            frases.append(s)

    # 4) Limpieza final + capitalización suave
    limpio = []
    for f in frases:
        f = f.strip(" .;:,")
        if not f:
            continue
        f = f[0].upper() + f[1:] if f else f
        limpio.append(f)

    # 5) Devolvemos en formato de viñetas
    return "<br>".join(f"• {f}." for f in limpio)


def keywords_top(texts: List[str], k: int = 8) -> List[str]:
    """
    Extraer palabras clave con TF-IDF.
    Funciona aunque haya 1 solo documento o sea muy corto.
    """
    STOP_ES = [
        "a","acá","ahora","al","algo","algunas","algunos","allí","allá","ante","antes","aquel","aquella","aquello",
        "aquellas","aquellos","aquí","así","aun","aunque","cada","como","con","contra","cual","cuando","de","del",
        "desde","donde","dos","el","él","ella","ellas","ellos","en","entre","era","eran","es","esa","esas","ese",
        "eso","esos","esta","está","están","estaba","estaban","estamos","estar","este","esto","estos","fue","fueron",
        "ha","han","hasta","hay","la","las","le","les","lo","los","más","me","mi","mis","mucho","muy","nada","ni",
        "no","nos","nosotros","o","otra","otras","otro","otros","para","pero","poco","por","porque","que","qué","se",
        "sea","según","ser","si","sí","siempre","sin","sobre","son","su","sus","también","tan","tanto","te","tenía",
        "tiene","tienen","toda","todas","todo","todos","tu","tus","un","una","unas","uno","unos","usted","y","ya"
    ]

    # limpiar texto y quitar stopwords
    cleaned = []
    for t in texts:
        t2 = re.sub(r"[^a-záéíóúñü0-9\s]", " ", (t or "").lower())
        toks = [w for w in t2.split() if w not in STOP_ES and len(w) > 2]
        cleaned.append(" ".join(toks) if toks else "")

    if not any(cleaned):
        return []

    vec = TfidfVectorizer(min_df=1, max_df=1.0, ngram_range=(1, 2), stop_words=None)
    X = vec.fit_transform(cleaned)
    if X.shape[1] == 0:
        return []

    scores = X.sum(axis=0).A1
    feats = vec.get_feature_names_out()
    idx = scores.argsort()[::-1][:k]
    return [feats[i] for i in idx]


def build_glossary(text: str, terms: List[str]) -> Dict[str, str]:
    """Glosario: primera oración donde aparece cada término."""
    sents = re.split(r"(?<=[\.\!\?])\s+", text or "")
    g = {}
    for t in terms:
        for s in sents:
            if t.lower() in (s or "").lower():
                g[t] = s.strip()
                break
        if t not in g:
            g[t] = "Concepto clave del material."
    return g


# ===================== Carga unificada =====================
def load_any(kind: str, file_bytes: bytes) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Devuelve (texto_completo, segmentos)
    - kind: 'txt' | 'pdf' | 'audio' | 'video'
    - segmentos: [{'t0':..., 't1':..., 'text':...}, ...] (en txt/pdf, t0/t1 = None)
    """
    if kind == "txt":
        txt = read_txt(file_bytes)
        blocks = [{"t0": None, "t1": None, "text": b} for b in split_blocks(txt)]
        return txt, blocks

    if kind == "pdf":
        txt = read_pdf(file_bytes)
        blocks = [{"t0": None, "t1": None, "text": b} for b in split_blocks(txt)]
        return txt, blocks

    if kind == "audio":
        segs = transcribe_audio(file_bytes)
        return " ".join(s["text"] for s in segs), segs

    if kind == "video":
        if not MOVIEPY_AVAILABLE:
            raise ImportError(
                "Video desactivado: instalá moviepy para habilitarlo.\n"
                "Comando:  python -m pip install moviepy imageio-ffmpeg"
            )
        wav = extract_audio_from_video(file_bytes)
        segs = transcribe_audio(wav)
        return " ".join(s["text"] for s in segs), segs

    raise ValueError("Tipo no soportado")
