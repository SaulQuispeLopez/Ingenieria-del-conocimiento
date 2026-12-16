CUSTOM_CSS = """
.gradio-container {
    background: radial-gradient(circle at 15% 10%, #0f172a 0%, #090d16 55%, #04060a 100%) !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.samm-hero {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.16) 0%, rgba(16, 185, 129, 0.12) 100%);
    border: 1px solid rgba(34, 211, 238, 0.35);
    border-radius: 16px;
    padding: 20px 26px;
    margin-bottom: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}
.samm-hero h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #22d3ee, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.samm-hero p {
    margin: 0 !important;
    color: #cbd5e1 !important;
    font-size: 0.95rem !important;
}
.samm-badge {
    display: inline-block;
    background: rgba(34, 211, 238, 0.15);
    color: #67e8f9;
    border: 1px solid rgba(34, 211, 238, 0.4);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 8px;
    letter-spacing: 0.5px;
}
button.primary {
    background: linear-gradient(90deg, #06b6d4 0%, #10b981 100%) !important;
    border: none !important;
    color: #041014 !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    border-radius: 10px !important;
    box-shadow: 0 4px 18px rgba(16, 185, 129, 0.35) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button.primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(34, 211, 238, 0.5) !important;
}
.block {
    border-radius: 14px !important;
    border-color: rgba(148, 163, 184, 0.16) !important;
    background: rgba(15, 23, 42, 0.72) !important;
}
"""

"""SAMM — API REST (FastAPI) + interfaz Gradio. Ejecutar: uvicorn app:app --host 0.0.0.0 --port 7860"""
import os, json, tempfile, logging
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import samm_core as core

MODELOS = Path(os.environ.get("SAMM_MODELOS", Path(__file__).parent / "models"))
SIN_HF = os.environ.get("SAMM_SIN_HF") == "1"          # pruebas locales sin descargar modelos de HuggingFace
WHISPER = os.environ.get("SAMM_WHISPER", "openai/whisper-large-v3-turbo")
log = logging.getLogger("samm")
app = FastAPI(title="SAMM — Sistema de Análisis Musical Multimodal",
              description="Línea B8 · IS056B Ingeniería del Conocimiento · UNCP 2026-II", version="1.0.0")
_cache = {}


def cargar(nombre):
    """Carga cada modelo una sola vez; devuelve None si no está disponible (la API sigue funcionando)."""
    if nombre in _cache:
        return _cache[nombre]
    obj = None
    try:
        if nombre == "cnn":
            import keras
            obj = keras.models.load_model(MODELOS / "cnn_espectrograma.keras")
        elif nombre == "fusion":
            obj = json.loads((MODELOS / "fusion.json").read_text())
        elif nombre == "tfidf":
            import joblib
            obj = joblib.load(MODELOS / "tfidf_lr.pkl")
        elif nombre == "nlp_meta":
            obj = json.loads((MODELOS / "nlp_meta.json").read_text())
        elif nombre == "ts":
            import keras, joblib
            meta = json.loads((MODELOS / "ts_meta.json").read_text())
            serie = pd.read_csv(MODELOS / "serie_semanal_generos.csv", index_col=0, parse_dates=True)
            obj = {"modelo": keras.models.load_model(MODELOS / "ts_generos.keras"),
                   "scaler": joblib.load(MODELOS / "ts_scaler.pkl"), "serie": serie[meta["generos"]], **meta,
                   "scaler_delta": joblib.load(MODELOS / "ts_scaler_delta.pkl") if meta.get("residual") else None}
        elif nombre == "artistas":
            df = pd.read_csv(MODELOS / "artistas_genero.csv")
            obj = dict(zip(df["artista_principal"].str.lower(), df["genero"]))
        elif SIN_HF:
            obj = None
        elif nombre == "hubert" and (MODELOS / "hubert_genero").exists():
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            obj = (AutoFeatureExtractor.from_pretrained(str(MODELOS / "hubert_genero")),
                   AutoModelForAudioClassification.from_pretrained(str(MODELOS / "hubert_genero")).eval())
        elif nombre == "whisper":
            from transformers import pipeline
            import torch as _th; obj = pipeline("automatic-speech-recognition", model=WHISPER, device=0 if _th.cuda.is_available() else -1, torch_dtype=_th.float16 if _th.cuda.is_available() else _th.float32)
        elif nombre == "beto" and (MODELOS / "beto_letras").exists():
            from transformers import pipeline
            obj = pipeline("text-classification", model=str(MODELOS / "beto_letras"), top_k=None,
                           truncation=True, max_length=256)
        elif nombre == "sentimiento":
            from pysentimiento import create_analyzer
            obj = create_analyzer(task="sentiment", lang="es")
    except Exception as e:
        log.warning("No se pudo cargar %s: %s", nombre, e)
        obj = None
    _cache[nombre] = obj
    return obj


def _guardar_temporal(archivo: UploadFile) -> str:
    sufijo = Path(archivo.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as f:
        f.write(archivo.file.read())
        return f.name


def predecir_genero(ruta):
    cnn = cargar("cnn")
    if cnn is None:
        raise HTTPException(503, "Modelo CNN no disponible")
    p_cnn = cnn.predict(core.audio_a_imagenes(ruta).astype(np.float32), verbose=0).mean(0)
    res = {"cnn": dict(zip(core.GENEROS_GTZAN, map(float, p_cnn)))}
    p = p_cnn
    hub = cargar("hubert")
    if hub is not None:
        import torch
        ext, mod = hub
        y16 = core.cargar_audio(ruta, sr=core.SR_HUBERT)
        with torch.no_grad():
            p_hub = torch.softmax(mod(**ext(y16, sampling_rate=core.SR_HUBERT, return_tensors="pt")).logits, -1)[0].numpy()
        res["hubert"] = dict(zip(core.GENEROS_GTZAN, map(float, p_hub)))
        p = core.fusion_tardia(p_cnn, p_hub, (cargar("fusion") or {"w_cnn": 0.5})["w_cnn"])
    res["fusion"] = dict(zip(core.GENEROS_GTZAN, map(float, p)))
    res["genero"] = core.GENEROS_GTZAN[int(np.argmax(p))]
    return res


def analizar_texto(texto):
    res = {}
    beto = cargar("beto")
    if beto is not None:
        res["genero_letra"] = max(beto(texto)[0], key=lambda d: d["score"])["label"]
        res["modelo_letra"] = "BETO"
    elif cargar("tfidf") is not None:
        tags = cargar("nlp_meta")["tags"]
        res["genero_letra"] = tags[int(cargar("tfidf").predict([texto])[0])]
        res["modelo_letra"] = "TF-IDF + LR"
    sent = cargar("sentimiento")
    if sent is not None:
        res["sentimiento"], res["sentimiento_probas"] = core.sentimiento_letra(sent, texto)
    return res


def tendencia(genero, semanas_hist=12):
    ts = cargar("ts")
    if ts is None or genero not in ts["generos"]:
        raise HTTPException(404, f"Género sin serie: {genero}")
    datos = ts["serie"].values.astype(np.float32)
    fut = core.pronostico_recursivo(ts["modelo"], datos[-ts["ventana"]:], ts["scaler"], 4, scaler_delta=ts["scaler_delta"])
    j = ts["generos"].index(genero)
    hist = ts["serie"][genero].tail(semanas_hist)
    return {"genero": genero,
            "historico_pct": {d.strftime("%Y-%m-%d"): round(float(v) * 100, 2) for d, v in hist.items()},
            "pronostico_pct": [round(float(v) * 100, 2) for v in fut[:, j]]}


@app.get("/salud")
def salud():
    return {m: cargar(m) is not None for m in ["cnn", "hubert", "whisper", "beto", "tfidf", "sentimiento", "ts"]}


@app.post("/genero")
def ep_genero(archivo: UploadFile = File(...)):
    return predecir_genero(_guardar_temporal(archivo))


@app.post("/letra")
def ep_letra(archivo: UploadFile = File(...)):
    asr = cargar("whisper")
    if asr is None:
        raise HTTPException(503, "Whisper no disponible")
    texto = core.colapsar_bucles(core.transcribir(asr, _guardar_temporal(archivo)))
    return {"letra": texto}


@app.post("/texto")
def ep_texto(texto: str = Form(...)):
    return analizar_texto(texto)


@app.get("/tendencia")
def ep_tendencia(genero: str = "urbano"):
    return tendencia(genero)


@app.post("/analizar")
def ep_analizar(archivo: UploadFile = File(...), artista: str = Form("")):
    ruta = _guardar_temporal(archivo)
    out = predecir_genero(ruta)
    asr = cargar("whisper")
    if asr is not None:
        out["letra"] = core.transcribir(asr, ruta, artista=artista)
        if out["letra"].strip():
            out.update(analizar_texto(out["letra"]))
    g_peru = (cargar("artistas") or {}).get(artista.strip().lower()) or core.GTZAN_A_PERU[out["genero"]]
    try:
        out["tendencia"] = tendencia(g_peru)
    except HTTPException:
        out["tendencia"] = None
    return out


#interfaz Gradio de app.py por una versión con gráfico de tendencia
from pathlib import Path

# ------------------------------------------------------------------ Interfaz Gradio en /ui
try:
    import gradio as gr
    from matplotlib.figure import Figure

    SENT_ES = {"POS": "Positivo", "NEU": "Neutro", "NEG": "Negativo"}

    def _grafico_tendencia(t):
        if not t:
            return None
        fechas = list(t["historico_pct"].keys())
        hist = list(t["historico_pct"].values())
        fut = list(t["pronostico_pct"])
        fig = Figure(figsize=(8, 3.4))
        ax = fig.subplots()
        n = len(hist)
        ax.plot(range(n), hist, marker="o", color="#1f77b4", label="Historico (Spotify Peru)")
        ax.plot(range(n - 1, n + len(fut)), [hist[-1]] + fut, marker="o", linestyle="--",
                color="#e8590c", label="Pronostico LSTM (4 semanas)")
        etiquetas = [f[5:] for f in fechas] + [f"+{i} sem" for i in range(1, len(fut) + 1)]
        ax.set_xticks(range(len(etiquetas)))
        ax.set_xticklabels(etiquetas, rotation=60, fontsize=7)
        ax.set_ylabel("% de streams")
        ax.set_title(f"Participacion del genero '{t['genero']}' en el Top 200 de Spotify Peru")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    def _ui(ruta, artista):
        if not ruta:
            return {}, "", "", {}, None, {}
        class _F:
            filename = ruta
            file = open(ruta, "rb")
        r = ep_analizar(_F(), artista or "")
        letra = r.get("letra", "")
        if r.get("genero_letra"):
            genero_letra = f"{r['genero_letra']}  (modelo: {r.get('modelo_letra', '')})"
        else:
            genero_letra = "Sin letra detectada (clip instrumental o voz poco clara)"
        sent = {SENT_ES.get(k, k): float(v) for k, v in (r.get("sentimiento_probas") or {}).items()}
        detalle = {k: v for k, v in r.items() if k not in ("cnn", "hubert", "fusion")}
        return r["fusion"], letra, genero_letra, sent, _grafico_tendencia(r.get("tendencia")), detalle

    

    with gr.Blocks(title="SAMM - Studio Edition", theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"), css=CUSTOM_CSS) as demo:
        gr.HTML("""
<style>
.gradio-container {
    background: radial-gradient(circle at 15% 10%, #0f172a 0%, #080c14 55%, #04060a 100%) !important;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
}
.samm-hero {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.18) 0%, rgba(16, 185, 129, 0.14) 100%);
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 16px;
    padding: 20px 26px;
    margin-bottom: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
}
.samm-hero h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #22d3ee, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.samm-hero p {
    margin: 0 !important;
    color: #cbd5e1 !important;
    font-size: 0.95rem !important;
}
.samm-badge {
    display: inline-block;
    background: rgba(34, 211, 238, 0.16);
    color: #67e8f9;
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-bottom: 8px;
    letter-spacing: 0.6px;
}
button.primary, .lg.primary {
    background: linear-gradient(90deg, #06b6d4 0%, #10b981 100%) !important;
    border: none !important;
    color: #041014 !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 18px rgba(16, 185, 129, 0.35) !important;
}
button.primary:hover, .lg.primary:hover {
    filter: brightness(1.08);
    box-shadow: 0 6px 24px rgba(34, 211, 238, 0.55) !important;
}
.block, .form {
    border-radius: 14px !important;
    border-color: rgba(34, 211, 238, 0.18) !important;
    background: rgba(15, 23, 42, 0.75) !important;
}
:root, .dark {
    --color-accent: #06b6d4 !important;
    --color-accent-soft: rgba(6, 182, 212, 0.15) !important;
    --button-primary-background-fill: linear-gradient(90deg, #06b6d4 0%, #10b981 100%) !important;
    --button-primary-text-color: #041014 !important;
}
</style>
<div class="samm-hero">
  <span class="samm-badge">FASE 7 | MOTOR MULTIMODAL Y MLOPS</span>
  <h1>SAMM - Análisis Musical Multimodal</h1>
  <p>Arquitectura integrada de Visión (CNN), Audio (DistilHuBERT + Whisper), NLP (BETO) y Series Temporales (LSTM - Spotify Perú).</p>
</div>
""")
        with gr.Row():
            with gr.Column():
                e_audio = gr.Audio(type="filepath", label="Clip de cancion")
                e_artista = gr.Textbox(label="Artista (opcional)")
                boton = gr.Button("Analizar", variant="primary")
            with gr.Column():
                s_genero = gr.Label(num_top_classes=5, label="Modulos 1 y 2 - Genero (CNN sobre espectrograma + DistilHuBERT)")
        s_letra = gr.Textbox(label="Modulo 2 - Letra transcrita (Whisper - hasta 4 min)", lines=10)
        with gr.Row():
            s_genero_letra = gr.Textbox(label="Modulo 3 - Genero segun la letra (BETO)")
            s_sent = gr.Label(label="Modulo 3 - Sentimiento de la letra")
        s_tend = gr.Plot(label="Modulo 4 - Tendencia del genero en Spotify Peru (LSTM)")
        with gr.Accordion("Respuesta completa de la API (JSON)", open=False):
            s_json = gr.JSON()
        boton.click(_ui, inputs=[e_audio, e_artista],
                    outputs=[s_genero, s_letra, s_genero_letra, s_sent, s_tend, s_json])

    app = gr.mount_gradio_app(app, demo, path="/ui", theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"), css=CUSTOM_CSS)
except Exception as e:
    log.warning("Gradio no disponible: %s", e)
