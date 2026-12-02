# gita

Herramientas de procesamiento de señales y aprendizaje automático del GITA Lab
(Universidad de Antioquia). La librería crece a medida que se necesitan funciones.

```python
import gita
print(gita.__version__)
```

## Instalación

Desde cualquier computador con Python ≥ 3.8 y git:

```bash
pip install git+https://github.com/Santiago6323/gita.git
```

Una versión fija (recomendado en experimentos, para que los resultados sean reproducibles):

```bash
pip install git+https://github.com/Santiago6323/gita.git@v0.2.0
```

Actualizar a la última versión:

```bash
pip install --upgrade --force-reinstall git+https://github.com/Santiago6323/gita.git
```

En el `requirements.txt` de un proyecto:

```
gita-lab @ git+https://github.com/Santiago6323/gita.git@v0.2.0
```

> El paquete se instala como `gita-lab` (`pip uninstall gita-lab`) y se importa como `gita`.
> No uses `pip install gita`: ese nombre en PyPI pertenece a otra herramienta.

## Módulos

### `gita.audio` — preprocesamiento

Lleva cualquier audio a mono, sin DC, 16 kHz y normalizado por pico. El orden es
mono → eliminar DC → remuestreo → normalización: el DC se quita antes de remuestrear
porque con offset el filtro del remuestreo produce transitorios en los bordes, y se
normaliza al final porque ese filtro cambia el pico. Dependencias: `numpy`, `scipy`, `soundfile` (incluidas en la
instalación base).

```python
from gita.audio import preprocesar, preprocesar_archivo, preprocesar_carpeta

# Un archivo: lee, procesa y guarda (crea las carpetas de salida si no existen)
preprocesar_archivo("original.wav", "procesado/original.wav")

# Un arreglo en memoria (1D mono o 2D (n, canales), como lo da soundfile.read)
senal_16k, fs = preprocesar(senal, fs_original)

# Una carpeta completa (mantiene subcarpetas; .flac -> .wav; salta los ya procesados)
resultado = preprocesar_carpeta("audios_originales/", "audios_16k/")
print(resultado["fallidos"])
```

| Función | Qué hace |
|---|---|
| `a_mono(senal)` | Promedia los canales: (n, canales) → (n,) |
| `eliminar_dc(senal)` | Resta la media de cada canal: y = x − media(x) |
| `remuestrear(senal, fs_origen, fs_destino=16000)` | Remuestreo polifásico con antialiasing (`scipy.signal.resample_poly`) |
| `normalizar_pico(senal, pico=1.0)` | Escala para que max(\|x\|) = pico; el silencio se deja igual |
| `preprocesar(senal, fs, fs_destino=16000, mono=True, quitar_dc=True, normalizar=True, pico=1.0)` | Las cuatro anteriores en orden; devuelve `(senal, fs_destino)` |
| `preprocesar_archivo(entrada, salida, ..., subtipo="PCM_16")` | Lo mismo de archivo a archivo; devuelve `(salida, fs_destino)` |
| `preprocesar_carpeta(entrada, salida, extensiones=(".wav", ".flac"), recursivo=True, sobrescribir=False, ...)` | Lo mismo para toda una carpeta, manteniendo subcarpetas; devuelve un dict con `procesados`, `saltados` y `fallidos` |

### `gita.audio.caracterizacion` — caracterización (DisVoice)

Todas las funciones de caracterización aceptan como entrada **una carpeta o una lista
de rutas** (p. ej. `seleccionar_datos(...)["seleccionados"]`).

**DisVoice** necesita su propio entorno de conda (TensorFlow, phonet...), así que gita no
lo importa: lo ejecuta como un proceso aparte con el Python de ese entorno. No hay que
instalar gita en el entorno de DisVoice. Dependencia en el entorno de gita: `pandas`.

El Python de DisVoice se busca en este orden:

1. el parámetro `python_disvoice="..."`
2. la variable de entorno `GITA_DISVOICE_PYTHON`
3. un entorno de conda llamado `disvoice` junto al entorno actual
   (p. ej. `envs/portables` → `envs/disvoice`): sin configurar nada

```python
from gita.audio.caracterizacion import caracterizar_disvoice

r = caracterizar_disvoice(
    "audios_16k/",                 # carpeta o lista de rutas
    ["phonation", "prosody"],      # una o varias dimensiones
    estaticas=True,                # un vector por audio
    dinamicas=True,                # un vector por frame (ambos modos en el mismo proceso)
    nan="preguntar",               # o "media", "mediana", "moda", "cero", "eliminar"
)
r["estaticas"]["phonation"]        # limpio. Columnas: id, ruta, características
r["dinamicas"]["phonation"]        # limpio. Columnas: id, ruta, frame, características
r["crudas"]["estaticas"]           # sin limpiar
r["limpieza"]                      # columnas e ids eliminados, estrategia aplicada
r["fallidos"]                      # audios que fallaron (dimension, tipo, ruta, error)
```

Después de extraer, limpia los NaN con `gita.caracteristicas.limpiar_nan` (por separado
para estáticas y dinámicas): borra las columnas todo-NaN y los audios fallidos, informa
cuántas filas tienen NaN y, con `nan="preguntar"`, pregunta en la consola qué hacer.
Un participante eliminado sale de todas las dimensiones.

Por defecto guarda todo en `caracteristicas/`, **relativa al directorio de trabajo** (en
Spyder con `%runfile --wdir`, la carpeta del script):

```
caracteristicas/
  phonation.csv            estáticas crudas (sin limpiar)
  phonation_dyn.csv        dinámicas crudas
  prosody.csv ...
  disvoice_estaticas.pkl   {dimension: DataFrame} limpio
  disvoice_dinamicas.pkl   {dimension: DataFrame} limpio
  errores_disvoice.csv     registro de audios que fallaron (con traceback)
```

| Función | Qué hace |
|---|---|
| `caracterizar_disvoice(entrada, dimensiones=("phonation",), estaticas=True, dinamicas=False, carpeta_salida="caracteristicas", sobrescribir=False, nan="preguntar", eliminar_filas_vacias=True, python_disvoice=None)` | Características de `phonation`, `prosody`, `articulation`, `phonological` y/o `glottal`, estáticas y/o dinámicas, en un solo proceso; las limpia y guarda un pkl por tipo. Devuelve `{"estaticas", "dinamicas", "crudas", "limpieza", "fallidos"}` |

- `id` es el nombre sin extensión y `ruta` distingue el mismo `id` en tareas distintas.
- Los NaN de DisVoice se conservan; los ±inf se convierten a NaN. Un audio que falla queda
  con su fila en NaN (estáticas) o sin frames (dinámicas), y su error en `fallidos`.
- Un CSV crudo que ya existe se carga en vez de extraerse de nuevo (`sobrescribir=True`
  para rehacerlo); la limpieza y el pkl se rehacen siempre. Si el CSV es de otra lista
  de audios, se detiene con un error.
  `carpeta_salida=None` no guarda nada.
- `phonological` exige audios a 16 kHz (con otra frecuencia phonet devuelve NaN): si
  alguno no lo está, se detiene antes de extraer.
- Dinámicas: qué es un frame depende de la dimensión (phonation: ventana sonora;
  articulation: onset sordo→sonoro; prosody: segmento sonoro; phonological: frame de
  phonet). Se avisa de los audios con menos de 20 frames.

### `gita.caracteristicas` — limpieza, IDs y selección de características

Funciona con cualquier característica (audio, IMU, EEG...). Todas las funciones aceptan
un DataFrame, un dict `{dimension: DataFrame}` o la ruta a un `.pkl`, y devuelven la
misma estructura. Columnas de metadatos: `id` (obligatoria), `ruta` y `frame` (dinámicas).

```python
from gita.caracteristicas import (cargar_pkl, limpiar_nan, obtener_clases, obtener_ids,
                                  seleccionar_caracteristicas, separar_por_clase)

c = cargar_pkl("caracteristicas/disvoice_estaticas.pkl")       # {"phonation": df, ...}

ids = obtener_ids(c, ruta_txt="ids_validos.txt")                # ids en todas las dimensiones
r = seleccionar_caracteristicas(c, "ids.csv", columna="id")     # o una lista de ids
c_filtrado = r["caracteristicas"]

# Etiquetas de clase a partir del texto de una columna (str.contains por clase)
df = c["phonation"]
y = obtener_clases(df["id"], {0: "GG", 1: "GU"})                 # o ["GG", "GU"]
y = obtener_clases(df["id"], ["GG", "GU"], sin_clase="nan")      # IDs de otros grupos -> NaN
df, y = df[y.notna()], y[y.notna()]

# Separar todas las dimensiones por clase (clase = carpeta padre de la ruta)
res = separar_por_clase(c, "ruta", ["CTR", "AD"],               # CTR=0, AD=1 por el orden
                        separador="/", parte=-2,                # .../AD/xxx.wav -> "AD"
                        sujeto=("id", "-", 0))                  # sujeto = id antes del primer "-"
dict_ad, dict_ctr = res["AD"], res["CTR"]                       # {"phonation": df, ...}
```

| Función | Qué hace |
|---|---|
| `limpiar_nan(caracteristicas, estrategia="preguntar", eliminar_filas_vacias=True)` | 1) borra columnas todo-NaN; 2) borra filas todo-NaN (audios fallidos); 3) informa cuántas filas tienen NaN y aplica `media`, `mediana`, `moda`, `cero` o `eliminar` (estáticas: participantes; dinámicas: frames). `"preguntar"` lo pregunta en la consola. Un participante eliminado sale de todas las dimensiones |
| `obtener_ids(caracteristicas, ruta_txt=None)` | IDs presentes en todas las dimensiones (sin repetir, en orden); opcionalmente los guarda en un `.txt` legible con `leer_ids` |
| `seleccionar_caracteristicas(caracteristicas, ids, columna=None)` | Como `seleccionar_datos`, pero sobre características: filtra a los IDs de una lista o archivo `.txt`/`.csv`. Devuelve `caracteristicas` e `ids_no_encontrados` |
| `obtener_clases(columna, patrones, regex=False, ignorar_mayusculas=False, sin_clase="error")` | Etiqueta cada fila según el texto de una columna (p. ej. `df["id"]`): aplica `str.contains` con el patrón de cada clase. `patrones`: lista (la etiqueta es el patrón) o dict `{etiqueta: patron}`. Patrones literales por defecto (`regex=True` para `^GG`, etc.). Un valor que coincide con dos clases da error; uno sin clase da error o NaN (`sin_clase="nan"`). Devuelve una `Series` con el índice de la columna |
| `separar_por_clase(caracteristicas, columna, patrones, separador=None, parte=-1, sujeto=None, etiquetas=None)` | Separa por clase con `obtener_clases` sobre `columna` (o solo sobre la parte `parte` al dividirla por `separador`, uno o varios). Agrega `clase` y `label` (orden de `patrones`, o `etiquetas`). Con `sujeto=(columna, separador, parte)` verifica que ningún sujeto quede en dos clases. Con un dict exige las mismas filas y clases en todas las dimensiones. Devuelve `{clase: DataFrame}` o `{clase: {dimension: DataFrame}}` |
| `extraer_parte(columna, separador, parte=-1)` | Divide cada valor por uno o varios separadores literales y devuelve la parte indicada (p. ej. `("id", "-", 0)` -> sujeto) |
| `guardar_pkl(caracteristicas, ruta)` / `cargar_pkl(ruta)` | Guarda y carga un DataFrame o un dict de DataFrames |

> Imputar con estadísticos de todos los datos antes de dividir en entrenamiento/prueba
> filtra información de prueba al entrenamiento. Para los experimentos finales conviene
> imputar dentro de cada partición.

### `gita.datos` — selección de archivos por IDs

Selecciona de una base de datos solo los archivos de una lista de IDs. El ID de un
archivo es su nombre sin extensión (`tarea1/ID001.wav` → `ID001`). No lee el contenido
de los archivos, así que sirve para audio, IMU, EEG, etc. Sin dependencias extra.

La selección es una **lista de rutas**: no se copia nada. Las funciones que procesan
varios archivos (p. ej. la caracterización) aceptan una carpeta **o** una lista de
rutas, gracias a `listar_archivos`.

```python
from gita.datos import seleccionar_datos

r = seleccionar_datos("audios_16k/", "ids.csv", columna="id")   # o una lista: ["ID001", ...]
print(r["ids_no_encontrados"])        # IDs de la lista sin ningún archivo

caracterizar("audios_16k/")           # todos los audios
caracterizar(r["seleccionados"])      # solo los de la lista
```

| Función | Qué hace |
|---|---|
| `listar_archivos(entrada, extensiones=(".wav",), recursivo=True)` | Normaliza la entrada: carpeta → sus archivos; archivo → `[archivo]`; lista → lista de `Path` (verifica que existan) |
| `leer_ids(ruta, columna=None)` | IDs de un `.txt` (uno por línea) o de una columna de un `.csv`/`.tsv` (separador `,` `;` o tabulación detectado solo); quita espacios y duplicados |
| `interseccion_ids(*listas, ruta_txt=None)` | IDs presentes en todas las listas (inner join), en el orden de la primera. Cada lista puede ser una lista de Python, un `.txt` o `(ruta_csv, columna)`. Ej.: `interseccion_ids(obtener_ids(c), "ids_gg.txt", ("demografia.csv", "id"))` |
| `seleccionar_por_ids(carpeta, ids, extensiones=(".wav",), recursivo=True)` | Rutas de los archivos cuyo nombre está en `ids`; devuelve un dict con `seleccionados` e `ids_no_encontrados`. Coincidencia exacta (`001` ≠ `1`, `id001` ≠ `ID001`) |
| `seleccionar_datos(carpeta, ids, carpeta_destino=None, columna=None, ...)` | `leer_ids` + `seleccionar_por_ids` en una llamada; `ids` es un archivo o una lista. Si nada coincide, lanza un error. Con `carpeta_destino`, además crea una carpeta de enlaces |
| `crear_enlaces(rutas, carpeta_base, carpeta_destino)` | Solo para herramientas externas que exigen una carpeta: crea enlaces simbólicos (sin copiar datos) manteniendo la estructura. La carpeta destino queda exactamente con la selección actual y nunca se tocan archivos reales |

### `gita.estadisticas` — comparación de grupos

Hace el ciclo completo de una prueba estadística entre grupos (p. ej. GG vs GU) a
partir de una tabla de metadatos: verifica los supuestos, elige la prueba, calcula el
tamaño del efecto e imprime un reporte. Los metadatos pueden ser un DataFrame o la ruta
a un `.csv`/`.tsv`/`.xlsx`, y se puede restringir el análisis a una lista de IDs (lista o
archivo, como en `gita.datos`). Dependencias: `pandas`; `matplotlib` para el diagrama
de cajas (`pip install "gita-lab[graficas]"`) y `openpyxl` para leer `.xlsx`
(`gita-lab[excel]`).

```python
from gita.estadisticas import prueba_continua, prueba_categorica

r = prueba_continua("metadatos.csv", "edad", "grupo", ids="ids.txt", boxplot=True)
print(r["prueba"], r["p"], r["efecto"])

r = prueba_categorica("metadatos.csv", "sexo", "grupo", ids="ids.txt")
print(r["tabla"])          # tabla de contingencia
print(r["supuestos"])      # regla de Cochran, esperada mínima, ...
```

Decisión de cada función:

- **Continua**: Shapiro-Wilk en cada grupo → si todos son normales, Levene decide entre
  t de Student (varianzas iguales) y t de Welch; si alguno no es normal (o tiene < 3
  datos), U de Mann-Whitney. Con más de 2 grupos: ANOVA / ANOVA de Welch / Kruskal-Wallis.
  Efecto: g de Hedges, r biserial por rangos, eta² o épsilon².
- **Categórica**: tabla de contingencia y frecuencias esperadas → chi-cuadrado (con
  corrección de Yates en 2x2) si se cumple la regla de Cochran (ninguna esperada < 1 y
  ≤ 20 % de celdas con esperada < 5; en 2x2 además n ≥ 20 y todas las esperadas ≥ 5);
  si no, Fisher exacta (Fisher-Freeman-Halton en tablas mayores, por Monte Carlo si la
  versión de scipy no la trae). Efecto: V de Cramér y, en 2x2, odds ratio.

En ambas se exige que no haya IDs repetidos (observaciones independientes), se excluyen
las filas con valores faltantes, se informa qué IDs de la lista no están en los metadatos
y el reporte termina con "Hay sesgo por <variable>" (p < alfa) o "No hay sesgo por <variable>".

| Función | Qué hace |
|---|---|
| `cargar_metadatos(metadatos, col_id="ID")` | DataFrame o ruta (`.csv`/`.tsv`/`.txt` con separador detectado solo, `.xlsx`/`.xls`) → DataFrame con los IDs como texto (conserva `001`) |
| `prueba_continua(metadatos, variable, grupo, ids=None, col_id="ID", alfa=0.05, boxplot=False, ruta_figura=None, verbose=True)` | Variable numérica por grupo; devuelve un dict con `descriptivos`, `normalidad`, `levene`, `prueba`, `estadistico`, `p`, `significativo`, `efecto`, `conclusion`, `figura`, ... |
| `prueba_categorica(metadatos, variable, grupo, ids=None, col_id="ID", alfa=0.05, n_simulaciones=100000, semilla=0, verbose=True)` | Variable categórica por grupo; devuelve un dict con `tabla`, `esperadas`, `supuestos`, `prueba`, `estadistico`, `p`, `gl`, `significativo`, `efecto`, `conclusion`, ... |

### `gita.modelos` — GMM: selección de M y distancias entre GMMs

Complementa a `sklearn.mixture.GaussianMixture` (que se usa directamente para ajustar
los GMMs) con lo que scikit-learn no trae: el barrido de M con AIC/BIC y distancias
entre dos GMMs. Recibe matrices de características (n_muestras, n_caracteristicas).
Dependencias: `scikit-learn`, `pandas`; `matplotlib` para la curva (`gita-lab[graficas]`).

```
AIC = -2 ln(L) + 2k
BIC = -2 ln(L) + k ln(n)
```

con L la verosimilitud máxima, k el número de parámetros libres y n el número de
muestras. El M adecuado es el que minimiza el criterio.

```python
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from gita.modelos import (seleccionar_m, graficar_seleccion_m,
                          distancia_bhattacharyya_gmm, distancia_mahalanobis_gmm)

# 1) GMM de referencia: elegir M con BIC y ajustar
escalador = StandardScaler().fit(X_ref)
Xs = escalador.transform(X_ref)
res = seleccionar_m(Xs, m_valores=[1, 2, 4, 8, 16, 32], random_state=0)
graficar_seleccion_m(res, titulo="Referencia")
m = int(res.loc[res["bic"].idxmin(), "m"])
gmm_ref = GaussianMixture(n_components=m, covariance_type="diag", random_state=0).fit(Xs)

# 2) Otro GMM (p. ej. todos los frames de una clase), con el MISMO escalador
gmm_a = GaussianMixture(n_components=4, covariance_type="diag", random_state=0).fit(
    escalador.transform(X_a))

# 3) Distancias (los GMMs pueden tener distinto M)
distancia_bhattacharyya_gmm(gmm_a, gmm_ref, random_state=0)
distancia_mahalanobis_gmm(gmm_a, gmm_ref)
```

| Función | Qué hace |
|---|---|
| `seleccionar_m(X, m_valores=range(1, 11), tipo_covarianza="diag", n_init=3, max_iter=200, reg_covar=1e-6, random_state=None)` | Ajusta un GMM para cada M; devuelve un DataFrame con `m`, `n_parametros`, `aic`, `bic`, `convergio` |
| `graficar_seleccion_m(resultados, titulo=None, ax=None)` | Curva AIC y BIC vs M, con el mínimo de cada una marcado; devuelve el `Axes` |
| `momentos_gmm(gmm)` | Media y covarianza globales del GMM (su gaussiana equivalente): mu = sum w_i mu_i, Sigma = sum w_i (Sigma_i + mu_i mu_i') - mu mu' |
| `distancia_mahalanobis_gmm(gmm_a, gmm_b)` | sqrt(delta' S^-1 delta) entre las gaussianas equivalentes, con S = (Sigma_a + Sigma_b) / 2. Mide la separación de los centros; no ve diferencias de forma |
| `distancia_bhattacharyya_gmm(gmm_a, gmm_b, n_muestras=20000, random_state=None)` | -ln ∫ sqrt(p_a p_b) dx, estimada por Monte Carlo muestreando de (p_a + p_b) / 2 (estimador acotado y estable). Compara las distribuciones completas; 0 si son idénticas |

> Entre mezclas de gaussianas no hay fórmula cerrada para Bhattacharyya: el valor es una
> estimación (error del orden de milésimas con 20 000 muestras). Fija `random_state`
> para resultados reproducibles.
>
> Con pocas muestras y muchas características, el BIC puede bajar sin parar al crecer M
> (las gaussianas colapsan sobre puntos o columnas casi constantes): limita `m_valores`,
> sube `reg_covar` o reduce la dimensión.

### `gita.audio.caracterizacion.wav2vec` — embeddings autosupervisados (en construcción)

Extracción de embeddings con modelos autosupervisados de voz (wav2vec 2.0, HuBERT,
WavLM...) congelados, independiente del clasificador que se use después. Dependencias:
`pip install "gita-lab[wav2vec]"` (`torch`, `transformers`).

```python
from gita.audio.caracterizacion.wav2vec import cargar_modelo, embeddings_senal, extraer_embeddings

m = cargar_modelo("facebook/wav2vec2-base-10k-voxpopuli-ft-en")   # GPU si hay
m["n_capas"], m["dim"], m["fs"]                                     # (13, 768, 16000)

import soundfile as sf
senal, fs = sf.read("audio.wav")
emb = embeddings_senal(senal, fs, m)            # (13, n_frames, 768), ~50 frames/s
emb12 = embeddings_senal(senal, fs, m, capas=-1)  # (n_frames, 768), última capa

# Varios audios (carpeta o lista de rutas): un DataFrame por capa
r = extraer_embeddings("audios_16k/", m)                       # media en el tiempo, todas las capas
r["embeddings"]["capa_12"]                                     # id, ruta, emb_0 ... emb_767
r = extraer_embeddings("audios_16k/", m, capas=-1, pooling=None,
                       carpeta_salida="caracteristicas")       # frames: id, ruta, frame, emb_*
```

| Función | Qué hace |
|---|---|
| `cargar_modelo(nombre, dispositivo=None)` | Carga desde Hugging Face o una carpeta local el backbone (`AutoModel`; de un checkpoint afinado para ASR descarta la cabeza CTC) y su `AutoFeatureExtractor`, en modo eval y sin gradientes. Devuelve `{"modelo", "extractor", "dispositivo", "nombre", "n_capas", "dim", "fs"}`; `n_capas` = 1 + capas Transformer |
| `embeddings_senal(senal, fs, modelo, capas=None)` | Una señal en memoria → embeddings por frame. Convierte a mono y remuestrea a `modelo["fs"]` (la normalización la hace el extractor); una sola pasada calcula todas las capas. `capas`: None (todas), int (admite -1) o lista. Devuelve `float32` `(n_capas_pedidas, n_frames, dim)`, o `(n_frames, dim)` con un int |
| `extraer_embeddings(entrada, modelo, capas=None, pooling="media", carpeta_salida=None)` | `embeddings_senal` sobre una carpeta o lista de rutas (`modelo` puede ser el dict o el nombre). Devuelve `{"embeddings": {"capa_<i>": DataFrame}, "fallidos", "tiempo_s", "modelo", "capas", "pooling"}`. `pooling="media"`: una fila por audio (`id`, `ruta`, `emb_*`); `None`: una por frame (`id`, `ruta`, `frame`, `emb_*`). Un audio que falla no detiene la extracción: fila de NaN (media) o sin frames, y su error en `fallidos`. Con `carpeta_salida` guarda `<modelo>_estaticas.pkl` / `<modelo>_dinamicas.pkl` y `errores_<modelo>.csv` |

> Las pruebas de este módulo se saltan si no hay `torch` (el CI no lo instala).

### `gita.modelos.autoencoder` — reducción de dimensión con un autoencoder

Entrena internamente un autoencoder (X → encoder → Z → decoder → X̂, minimizando el MSE
de reconstrucción, sin etiquetas) y devuelve el espacio latente Z. Recibe un array
`(n_muestras, n_caracteristicas)`, un DataFrame (usa todas las columnas salvo `id`,
`ruta`, `frame`, que se conservan en la salida) o un dict `{capa: matriz}`, con el que
entrena un autoencoder independiente por capa y devuelve todo por capa. Dependencias:
`pip install "gita-lab[autoencoder]"` (`torch`).

```python
from gita.modelos import entrenar_autoencoder, codificar

r = entrenar_autoencoder(X_train, dim_latente=32)          # 768 -> 157 -> 32 -> 157 -> 768
Z_train = r["latente"]                                     # (n, 32) o DataFrame id, ruta, z_0..z_31
Z_test = codificar(r["autoencoder"], X_test)               # mismo espacio, mismo escalador
r["historial"]                                             # pérdidas por época

# Un autoencoder por capa: pasar el dict de capas (p. ej. de extraer_embeddings)
r = entrenar_autoencoder(emb["embeddings"], dim_latente=32)  # {"capa_0": df, ..., "capa_12": df}
r["latente"]["capa_12"]                                    # espacio latente de la capa 12
Z_test = codificar(r["autoencoder"], emb_test["embeddings"])  # dict por capa
```

| Función | Qué hace |
|---|---|
| `entrenar_autoencoder(X, dim_latente, capas_ocultas=None, estandarizar=True, epocas=500, paciencia=20, lr=1e-3, weight_decay=0.0, tam_lote=64, validacion=0.1, semilla=42, dispositivo=None)` | Estandariza X (`StandardScaler`), entrena con Adam y parada temprana sobre una fracción `validacion` de las filas, y se queda con los pesos de la mejor época. Encoder: ocultas con ReLU y latente lineal; decoder espejo. `capas_ocultas` por defecto: una capa con la media geométrica de la entrada y el latente; `[]` = lineal. Devuelve `{"latente", "autoencoder", "historial", "mejor_epoca", "error_reconstruccion"}` |
| `codificar(autoencoder, X)` | Lleva datos nuevos al espacio latente con la red y el escalador del entrenamiento (en un DataFrame, alinea las columnas por nombre) |

> Entrenar el autoencoder solo con los datos de entrenamiento y usar `codificar` para los
> de prueba; entrenarlo con todos filtra información de prueba al entrenamiento.

## Estructura

```
src/gita/        código de la librería (un subpaquete por área: audio, modelos, ...)
src/gita/audio/_workers/  scripts que se ejecutan con el Python de otros entornos (DisVoice)
tests/           pruebas (pytest)
pyproject.toml   metadatos, versión y dependencias
```

## Desarrollo

```bash
git clone https://github.com/Santiago6323/gita.git
cd gita
pip install -e ".[dev]"   # editable: los cambios en src/ se ven sin reinstalar
pytest
```

Para publicar una versión nueva:

1. Agregar la función en el subpaquete que corresponda, con su prueba en `tests/`
   y sus dependencias en `pyproject.toml`.
2. Subir `version` en `pyproject.toml` (p. ej. `0.0.1` → `0.1.0`).
3. `git commit`, `git tag v0.1.0`, `git push && git push --tags`.

## Licencia

MIT
