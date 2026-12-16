# SAMM — Sistema de Análisis Musical Multimodal

Proyecto Final de **Ingeniería del Conocimiento (IS056B)** · Universidad Nacional del Centro del Perú · 2026-II
Docente: Msc. Jaime Antonio Huaytalla Pariona · Línea temática **B8. Clasificación y Análisis Multimodal de Música/Podcasts**

SAMM recibe un clip de una canción y, de forma opcional, el nombre del artista. Devuelve:

- el **género musical** del clip,
- la **letra transcrita**, con su género y su sentimiento,
- la **tendencia del género** en el Top 200 de Spotify Perú, con un pronóstico de 4 semanas.

| Recurso | Enlace |
|---|---|
| Modelos entrenados y app lista para ejecutar (Hugging Face Hub) | [SaulQuispeL/samm-analisis-musical-multimodal](https://huggingface.co/SaulQuispeL/samm-analisis-musical-multimodal) |
| Notebook en Google Colab | [Abrir en Colab](https://colab.research.google.com/drive/1jT66eotVm9vq4enkunC3RMXsmFET0Omq?usp=sharing) |
| Informe IEEE (Overleaf, solo lectura) | [Abrir en Overleaf](https://www.overleaf.com/project/6b1f568cb820a28df88a5357/share#55a7269a3dae65a7f8278147e5dc1b201588ce6167d6a622) |
| Informe en PDF | [docs/SAMM_Informe_IEEE.pdf](docs/SAMM_Informe_IEEE.pdf) |

![Interfaz de SAMM analizando un clip](reports/figuras/captura_ui.png)

## Integrantes y roles

| Integrante | Rol |
|---|---|
| Hurtado Pastrana, Sebastián Katsari | `[rol]` |
| Quispe Lopez, Joseph Saul | `[rol]` |
| Quispe Garcia, D'Alessandro Del Piero | `[rol]` |
| Quiroz Vilchez, Rony | `[rol]` |

Roles del proyecto: líder/integrador y despliegue · responsable de imagen y serie temporal · responsable de NLP · responsable de audio.

## Arquitectura: 4 modalidades

```
                 ┌─► Mel-espectrograma ─► CNN (imagen) ──────┐
Clip de audio ───┤                                           ├─► Fusión tardía ─► GÉNERO
                 ├─► DistilHuBERT (audio) ───────────────────┘
                 └─► Whisper (audio) ─► LETRA ─► BETO + pysentimiento (texto) ─► género de la letra y SENTIMIENTO

Artista (o género predicho) ─► género en Perú ─► LSTM (serie temporal) ─► TENDENCIA + pronóstico de 4 semanas
```

| Módulo | Modalidad | Enfoques comparados | Modelo elegido |
|---|---|---|---|
| Género desde el espectrograma | Imagen | CNN desde cero · EfficientNetB0 con extracción de rasgos · EfficientNetB0 con fine-tuning en 2 fases | CNN desde cero |
| Género desde la onda | Audio | DistilHuBERT (`ntu-spml/distilhubert`) con fine-tuning | — |
| Transcripción de la letra | Audio | Whisper tiny / base / small, con decodificación estándar y robusta | Decodificación robusta; la API usa `whisper-large-v3-turbo` |
| Género de la letra | Texto | TF-IDF + regresión logística · Embedding + BiLSTM · BETO (`dccuchile/bert-base-spanish-wwm-cased`) | BETO |
| Sentimiento de la letra | Texto | pysentimiento (modelo preentrenado en español) | — |
| Tendencia del género en Perú | Serie temporal | Ingenuo · LSTM · GRU · LSTM residual · GRU residual | LSTM residual |

## Resultados (conjunto de prueba)

| Módulo | Métrica | Resultado |
|---|---|---|
| Imagen: CNN desde cero | F1 macro (150 canciones) | **0.862** (fine-tuning: 0.722; extracción de rasgos: 0.660) |
| Audio: DistilHuBERT | F1 macro | 0.755 |
| Fusión CNN fine-tuning + HuBERT | F1 macro | 0.830 (frente a 0.755 del mejor modelo solo) |
| Audio: Whisper small, decodificación robusta | WER (20 canciones en español, Jam-ALT) | **0.280** (estándar: 1.298) |
| Texto: BETO | F1 macro (5 géneros, 2 151 letras) | **0.632** (TF-IDF: 0.601; BiLSTM: 0.468) |
| Serie temporal: LSTM residual | MAE en puntos porcentuales | 0.43 (ingenuo: 0.41; LSTM de nivel: 3.52) |

Las métricas del modelo en producción están en [`reports/metricas.json`](reports/metricas.json) y las figuras en [`reports/figuras/`](reports/figuras/). El análisis completo está en el informe.

## Datasets

| Dataset | Uso | Fuente | Licencia |
|---|---|---|---|
| GTZAN Genre Collection (Tzanetakis y Cook, 2002) | Imagen y audio: 1 000 clips de 30 s, 10 géneros | [Kaggle `andradaolteanu/gtzan-dataset-music-genre-classification`](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) | Sin licencia formal; el autor lo distribuye para investigación. Los audios pertenecen a sus titulares; uso solo académico. |
| Jam-ALT, subconjunto en español | Audio: WER de Whisper (20 canciones) | [HuggingFace `jamendolyrics/jam-alt`](https://huggingface.co/datasets/jamendolyrics/jam-alt) | Cada canción tiene su propia licencia Creative Commons de Jamendo (CC BY, CC BY-SA, CC BY-NC-SA, CC BY-ND, etc.). |
| Genius Song Lyrics with Language Information | Texto: 265 411 letras en español con género | [Kaggle `carlosgdcj/genius-song-lyrics-with-language-information`](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information) | `[completar con la licencia que figura en Kaggle]`. Las letras tienen derechos de autor: no se publican en este repositorio. |
| Spotify Charts | Serie temporal: Top 200 diario de Perú, 2017–2021 | [Kaggle `dhruvildave/spotify-charts`](https://www.kaggle.com/datasets/dhruvildave/spotify-charts) | `[completar con la licencia que figura en Kaggle]` |
| Etiquetado propio de artistas | Serie temporal: género de los 100 artistas con más streams en Perú | [`config/artistas_genero.csv`](config/artistas_genero.csv) | Elaborado por el grupo |

**Etiquetado propio.** Se tomaron los 100 artistas con más streams en Perú entre 2017 y 2021 (81 % del total). Cada uno recibió un único género principal del periodo, entre: urbano, pop, cumbia, salsa, rock, balada, electrónica y otros. Los artistas fuera de esa lista se cuentan como "otros".

## Cómo ejecutarlo

### 1. Notebook de entrenamiento (Google Colab)

1. Abre el notebook con el enlace de Colab de arriba (o `notebooks/SAMM_Pipeline_B8_v2.ipynb`) y elige **Entorno de ejecución → GPU T4**.
2. Guarda tus credenciales de Kaggle (`KAGGLE_USERNAME` y `KAGGLE_KEY`) en los *Secrets* de Colab (ícono de la llave).
3. Coloca `config/artistas_genero.csv` en `MyDrive/SAMM/config/`.
4. Ejecuta todas las celdas. El notebook monta Google Drive, descarga los datos, entrena y evalúa cada módulo, registra los experimentos en MLflow y arma la carpeta `app/`.

En la celda de configuración del notebook (`CONFIG`, que se exporta a `config/params.yaml`): con `USAR_CACHE: True`, los modelos que ya existen en Drive se recargan y solo se entrena lo que falta; con `MODO_DEMO: True`, el flujo completo corre en pocos minutos con datos sintéticos.

### 2. API y la interfaz (servidor local)

La app y los modelos entrenados están publicados en Hugging Face Hub, así que no hace falta volver a entrenar. Con Python 3.12:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('SaulQuispeL/samm-analisis-musical-multimodal', local_dir='samm_app')"
cd samm_app
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```

Luego abre `http://localhost:7860/docs` (API documentada) y `http://localhost:7860/ui` (interfaz).

La primera vez, la app descarga de Hugging Face los modelos preentrenados que usa sin reentrenar (Whisper y el modelo de sentimiento). Variables de entorno opcionales:

| Variable | Uso | Valor por defecto |
|---|---|---|
| `SAMM_MODELOS` | Carpeta de los modelos entrenados | `./models` |
| `SAMM_WHISPER` | Modelo de Whisper para transcribir (por ejemplo, `openai/whisper-small` en equipos sin GPU) | `openai/whisper-large-v3-turbo` |
| `SAMM_SIN_HF` | Con `1`, no descarga modelos de Hugging Face (solo CNN, TF-IDF y serie) | — |

También se puede construir con Docker desde esa misma carpeta: `docker build -t samm . && docker run -p 7860:7860 samm`.

Para compartir el servidor local con un enlace público temporal (por ejemplo, durante la defensa): `cloudflared tunnel --url http://localhost:7860`.

## Endpoints de la API

| Método y ruta | Entrada | Salida |
|---|---|---|
| `GET /salud` | — | Qué modelos están cargados |
| `POST /genero` | Archivo de audio | Probabilidades de la CNN, de HuBERT y de la fusión |
| `POST /letra` | Archivo de audio | Letra transcrita con Whisper |
| `POST /texto` | Texto de una letra | Género de la letra (BETO) y sentimiento |
| `GET /tendencia?genero=urbano` | Género peruano | 12 semanas de histórico y pronóstico de 4 semanas (%) |
| `POST /analizar` | Audio + artista (opcional) | Todo lo anterior en una sola respuesta |
| `/ui` | — | Interfaz Gradio |

Ejemplo:

```bash
curl -X POST "http://localhost:7860/analizar" -F "archivo=@cancion.mp3" -F "artista=Bad Bunny"
```

## MLOps

- **Registro de experimentos (MLflow):** cada entrenamiento guarda sus parámetros, métricas y modelo. Los mejores modelos se registran en el Model Registry con el alias `produccion` (`SAMM-imagen-genero` y `SAMM-serie-generos-peru`).
- **Configuración centralizada:** todos los hiperparámetros están en [`config/params.yaml`](config/params.yaml).
- **Pipeline con DVC:** [`dvc.yaml`](dvc.yaml) vuelve a ejecutar el pipeline solo si cambian el notebook, el código, el etiquetado o los parámetros. `dvc metrics diff` compara métricas entre versiones.
- **Reproducibilidad:** semilla fija (42), versiones exactas en [`app/requirements.txt`](app/requirements.txt) y [`Dockerfile`](app/Dockerfile).
- **Servicio separado del entrenamiento:** [`src/samm_core.py`](src/samm_core.py) tiene las funciones que usan tanto el notebook como la API.

Para versionar los datos con DVC en una copia local del repositorio:

```bash
pip install dvc
dvc init
dvc add data/raw/charts.csv data/raw/song_lyrics.csv
git add data/raw/*.dvc dvc.yaml .gitignore && git commit -m "Datos versionados con DVC"
dvc repro
```

## Estructura del repositorio

```
SAMM-B8/
├── notebooks/SAMM_Pipeline_B8_v2.ipynb   pipeline completo (Colab)
├── src/samm_core.py                     funciones compartidas notebook ↔ API
├── app/                                 API FastAPI + interfaz Gradio
│   ├── app.py
│   ├── samm_core.py                     copia para el contenedor Docker
│   ├── Dockerfile
│   └── requirements.txt
├── config/
│   ├── params.yaml                      hiperparámetros
│   └── artistas_genero.csv              etiquetado propio
├── reports/
│   ├── metricas.json
│   └── figuras/
├── docs/SAMM_Informe_IEEE.pdf
└── dvc.yaml
```

## Limitaciones

GTZAN no tiene géneros latinos y está mayormente en inglés; un reggaetón o una cumbia se asignan a la clase más parecida. La serie de Spotify llega hasta 2021. El modelo de sentimiento se entrenó con tuits, no con letras. El detalle está en la sección de Conclusiones del informe.
