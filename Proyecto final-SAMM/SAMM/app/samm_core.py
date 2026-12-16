"""samm_core.py — Funciones compartidas entre el notebook de entrenamiento y la API de SAMM (B8)."""
import re
import numpy as np

GENEROS_GTZAN = ["blues", "classical", "country", "disco", "hiphop",
                 "jazz", "metal", "pop", "reggae", "rock"]
SR, SR_HUBERT, DURACION_S, SEG_S, N_MELS, IMG = 22050, 16000, 30, 10, 128, 224

# Equivalencia GTZAN -> categorías usadas en el etiquetado de Perú (supuesto documentado en el informe)
GTZAN_A_PERU = {"hiphop": "urbano", "reggae": "urbano", "pop": "pop", "rock": "rock",
                "metal": "rock", "disco": "electronica", "blues": "otros", "jazz": "otros",
                "classical": "otros", "country": "otros"}


# ---------------------------------------------------------------- AUDIO -> IMAGEN
def cargar_audio(ruta, sr=SR, duracion=DURACION_S):
    """Carga mono a `sr` Hz y rellena con ceros hasta `duracion` segundos."""
    import librosa
    y, _ = librosa.load(ruta, sr=sr, mono=True, duration=duracion)
    objetivo = int(sr * duracion)
    if len(y) < objetivo:
        y = np.pad(y, (0, objetivo - len(y)))
    return y.astype(np.float32)


def segmentar(y, sr=SR, seg_s=SEG_S):
    """Divide la señal en segmentos sin solapamiento de `seg_s` segundos."""
    n = int(sr * seg_s)
    return [y[i * n:(i + 1) * n] for i in range(len(y) // n)]


def espectrograma_img(seg, sr=SR, n_mels=N_MELS, img=IMG):
    """Mel-espectrograma en dB -> imagen uint8 (img, img, 3) lista para una CNN de ImageNet."""
    import librosa
    from PIL import Image
    S = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)
    S_db = librosa.power_to_db(S, ref=np.max)            # rango aproximado [-80, 0] dB
    S01 = np.clip((S_db + 80.0) / 80.0, 0.0, 1.0)[::-1]  # frecuencias graves abajo
    im = Image.fromarray((S01 * 255).astype(np.uint8)).resize((img, img), Image.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    return np.stack([a, a, a], axis=-1)


def audio_a_imagenes(ruta, sr=SR):
    """Un clip -> arreglo (n_segmentos, IMG, IMG, 3) uint8."""
    y = cargar_audio(ruta, sr=sr)
    return np.stack([espectrograma_img(s, sr=sr) for s in segmentar(y, sr=sr)])


# ---------------------------------------------------------------- TEXTO
_CABECERA = re.compile(r"\[[^\]]*\]")            # [Coro], [Verso 1: ...]


def limpiar_letra(t):
    """Quita cabeceras tipo [Coro] y espacios repetidos; conserva tildes y ñ."""
    t = _CABECERA.sub(" ", str(t))
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def normalizar_texto(t):
    """Minúsculas y sin puntuación: base común para TF-IDF y para calcular el WER."""
    t = limpiar_letra(t).lower()
    t = re.sub(r"[^a-z0-9áéíóúüñ' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def colapsar_bucles(texto, max_rep=3, max_n=6):
    """Recorta repeticiones seguidas de una misma palabra o frase (n-grama) a `max_rep` veces.
    Whisper a veces entra en bucles ("mamá mamá mamá ..."); un coro real rara vez repite más de 3 veces seguidas."""
    toks = str(texto).split()
    for n in range(1, max_n + 1):
        out, i = [], 0
        while i < len(toks):
            gram, reps = toks[i:i + n], 1
            while len(gram) == n and toks[i + reps * n:i + (reps + 1) * n] == gram:
                reps += 1
            if reps > max_rep:
                out += gram * max_rep
                i += reps * n
            else:
                out.append(toks[i])
                i += 1
        toks = out
    return " ".join(toks)


def wer_corpus(referencias, hipotesis, colapsar=False, max_rep=3):
    """WER del corpus completo tras normalizar ambos textos (opcional: sin bucles de repetición)."""
    import jiwer
    refs = [normalizar_texto(r) for r in referencias]
    hyps = [normalizar_texto(h) for h in hipotesis]
    if colapsar:
        hyps = [colapsar_bucles(h, max_rep=max_rep) for h in hyps]
    return jiwer.wer(refs, hyps)


# ---------------------------------------------------------------- WHISPER
WHISPER_GEN = {"task": "transcribe"}
# Decodificación robusta recomendada para Whisper: si un fragmento sale muy repetitivo (razón de compresión alta)
# o con baja confianza, se vuelve a decodificar con más temperatura; no se condiciona en el texto previo.
WHISPER_ROBUSTO = {"condition_on_prev_tokens": False, "compression_ratio_threshold": 1.35,
                   "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "logprob_threshold": -1.0,
                   "no_speech_threshold": 0.6}
_AVISO_WHISPER = []


def transcribir(asr, ruta, robusto=True, *args, **kwargs):
    """Separa voz con Demucs, detecta idioma y aplica perfil VAD/Beam optimo para ES o EN."""
    import re
    import librosa
    import numpy as np
    import torch
    from scipy.signal import butter, sosfilt

    y, sr = librosa.load(ruta, sr=16000, mono=True, duration=300)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # 1. Separar pista vocal pura con Demucs (htdemucs) en GPU
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        if not hasattr(transcribir, "_demucs"):
            m = get_model("htdemucs")
            m.eval()
            if torch.cuda.is_available():
                m.cuda()
            transcribir._demucs = m
        m = transcribir._demucs
        y_44 = librosa.resample(y, orig_sr=16000, target_sr=m.samplerate)
        wav = torch.tensor(y_44, dtype=torch.float32).unsqueeze(0).repeat(2, 1).unsqueeze(0)
        if torch.cuda.is_available():
            wav = wav.cuda()
        with torch.no_grad():
            fuentes = apply_model(m, wav, shifts=2, split=True, overlap=0.25)
        idx_voz = m.sources.index("vocals")
        voz_44 = fuentes[0, idx_voz].mean(dim=0).cpu().numpy()
        y_voz = librosa.resample(voz_44, orig_sr=m.samplerate, target_sr=16000).astype(np.float32)
    except Exception:
        sos = butter(3, [85, 6500], btype="bandpass", fs=sr, output="sos")
        y_voz = sosfilt(sos, y).astype(np.float32)

    if np.max(np.abs(y_voz)) > 0:
        y_voz = y_voz / np.max(np.abs(y_voz))

    art_limpio = str(kwargs.get("artista", args[0] if args else "") or "").strip()

    try:
        from faster_whisper import WhisperModel
        if not hasattr(transcribir, "_fw"):
            disp = "cuda" if torch.cuda.is_available() else "cpu"
            comp = "float16" if disp == "cuda" else "int8"
            transcribir._fw = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device=disp, compute_type=comp)
        fw = transcribir._fw

        # 2. Detectar idioma dominante en el tramo de 30s con mayor energia vocal
        mejor_ini, mejor_e = 0, -1.0
        for i in range(0, max(1, len(y_voz) - 30 * sr), 10 * sr):
            e = float(np.mean(y_voz[i:i + 30 * sr] ** 2))
            if e > mejor_e:
                mejor_e, mejor_ini = e, i
        _, info_lang = fw.transcribe(y_voz[mejor_ini:mejor_ini + 30 * sr], beam_size=1, vad_filter=False)
        idioma = info_lang.language

        # 3. Perfil adaptativo: protege melismas/coros en ingles sin afectar el espanol
        if idioma == "en":
            vad_cfg = dict(threshold=0.20, min_silence_duration_ms=1100, speech_pad_ms=400)
            rep_pen = 1.08
            prompt = f"Song lyrics by {art_limpio}:" if art_limpio else "Song lyrics in English:"
        else:
            vad_cfg = dict(threshold=0.32, min_silence_duration_ms=600, speech_pad_ms=300)
            rep_pen = 1.15
            prompt = f"Letra de {art_limpio}:" if art_limpio else "Letra de cancion en espanol:"

        segmentos, _ = fw.transcribe(
            y_voz,
            language=idioma,
            beam_size=5,
            best_of=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters=vad_cfg,
            repetition_penalty=rep_pen,
            initial_prompt=prompt,
        )
        frases = [s.text.strip() for s in segmentos if s.text and s.text.strip()]
        texto = " ".join(frases)
    except Exception:
        res = asr({"raw": y_voz, "sampling_rate": sr}, chunk_length_s=30, stride_length_s=(5, 3), batch_size=4)
        texto = res.get("text", "").strip()

    for cierre in ("Thank you.", "Thank you", "Thanks for watching.", "Subt?tulos realizados por"):
        if texto.endswith(cierre):
            texto = texto[:-len(cierre)].strip()
    texto = re.sub(r"([\w']{1,5})(?:[-\s,]+){3,}", r"-", texto, flags=re.IGNORECASE)
    return colapsar_bucles(texto, max_rep=2, max_n=6)


# ---------------------------------------------------------------- SERIE TEMPORAL
def crear_ventanas(X_in, Y_out, ventana):
    """Ventanas deslizantes: X[t-ventana:t] -> Y[t]. Devuelve (n, ventana, k) y (n, k)."""
    Xs, ys = [], []
    for i in range(len(X_in) - ventana):
        Xs.append(X_in[i:i + ventana])
        ys.append(Y_out[i + ventana])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def a_participacion(salida, ultima, scaler_delta=None):
    """Convierte la salida del modelo en participaciones. Modelo residual: última semana + cambio predicho."""
    salida = np.atleast_2d(salida)
    if scaler_delta is None:
        return salida
    p = np.clip(np.atleast_2d(ultima) + scaler_delta.inverse_transform(salida), 0.0, None)
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-9, None)


def pronostico_recursivo(modelo, ventana_cruda, scaler, pasos, scaler_delta=None):
    """Pronostica `pasos` semanas realimentando cada predicción (participaciones sin escalar)."""
    hist = [np.asarray(v, dtype=np.float32) for v in ventana_cruda]
    salida = []
    for _ in range(pasos):
        x = scaler.transform(np.array(hist[-len(ventana_cruda):]))[None, ...]
        p = a_participacion(modelo.predict(x, verbose=0), hist[-1], scaler_delta)[0]
        salida.append(p)
        hist.append(p)
    return np.array(salida)


# ---------------------------------------------------------------- FUSIÓN
def fusion_tardia(p_a, p_b, w):
    """Promedio ponderado de probabilidades: w * p_a + (1 - w) * p_b."""
    return w * np.asarray(p_a) + (1.0 - w) * np.asarray(p_b)


def buscar_peso(p_a, p_b, y_true, paso=0.05):
    """Elige w en [0, 1] que maximiza el F1 macro en validación."""
    from sklearn.metrics import f1_score
    mejor_w, mejor_f1 = 0.5, -1.0
    for w in np.round(np.arange(0.0, 1.0 + 1e-9, paso), 2):
        f1 = f1_score(y_true, fusion_tardia(p_a, p_b, w).argmax(1), average="macro")
        if f1 > mejor_f1:
            mejor_w, mejor_f1 = float(w), float(f1)
    return mejor_w, mejor_f1

def sentimiento_letra(analizador, texto, palabras=40, max_frag=6):
    """Sentimiento POS/NEU/NEG promediando fragmentos (robertuito admite ~128 tokens)."""
    toks = limpiar_letra(texto).split()
    frags = [" ".join(toks[i:i + palabras]) for i in range(0, len(toks), palabras)][:max_frag] or [""]
    probs = [analizador.predict(f).probas for f in frags]
    media = {k: float(np.mean([p[k] for p in probs])) for k in ["POS", "NEU", "NEG"]}
    return max(media, key=media.get), media


# ---------------------------------------------------------------- CAPA DE AUMENTO (Keras)
try:
    import keras
    import tensorflow as tf

    @keras.saving.register_keras_serializable(package="samm")
    class SpecAugment(keras.layers.Layer):
        """Enmascara una franja de frecuencia y otra de tiempo al azar (solo en entrenamiento)."""
        def __init__(self, max_ancho=24, **kw):
            super().__init__(**kw)
            self.max_ancho = max_ancho

        def call(self, x, training=None):
            if not training:
                return x
            n, L = tf.shape(x)[0], tf.shape(x)[1]
            def mascara(eje):
                ini = tf.random.uniform([n, 1], 0, L - self.max_ancho, dtype=tf.int32)
                anc = tf.random.uniform([n, 1], 0, self.max_ancho, dtype=tf.int32)
                pos = tf.range(L)[None, :]
                m = tf.cast((pos < ini) | (pos >= ini + anc), x.dtype)
                return m[:, :, None, None] if eje == 1 else m[:, None, :, None]
            return x * mascara(1) * mascara(2)

        def get_config(self):
            return {**super().get_config(), "max_ancho": self.max_ancho}
except ImportError:          # la API ligera puede no tener TensorFlow
    SpecAugment = None
