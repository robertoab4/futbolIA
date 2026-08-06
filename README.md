# Fútbol 2D

Aplicación local para preprocesar vídeos horizontales de fútbol y revisar el partido mediante:

- vídeo interactivo con cajas, números tácticos, roles y líneas;
- mapa 2D sincronizado;
- selección de jugadores y distancias estimadas;
- mapas de calor;
- CSV, JSON, PNG y MP4 anotado;
- correcciones manuales persistentes;
- caché para no repetir la inferencia con la misma configuración.

La prioridad es el vídeo interactivo. El mapa 2D es una vista complementaria.

## Instalación en Windows

Abre PowerShell en la carpeta del proyecto:

```powershell
cd C:\Users\rober\Documents\Futbol
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### NVIDIA / CUDA

Para una GPU NVIDIA compatible instala después la compilación CUDA:

```powershell
python -m pip install --force-reinstall -r requirements-cuda.txt
```

Comprueba que la tarjeta está disponible:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

En este equipo el resultado validado es PyTorch `2.12.1+cu130`, CUDA activa y `NVIDIA GeForce RTX 3080`.

## Ejecutar

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Abre `http://localhost:8501` si el navegador no se abre automáticamente.

### Qué carpeta contiene cada cosa

La raíz ya está ordenada: los ZIP originales están en `club_data\entrenamiento\combinado\dataset\archives`, los modelos en la carpeta central `weights`, los registros en `club_data\logs` y los resultados de cada categoría en `club_data\equipos\<categoria>\analisis`.

Consulta [ESTRUCTURA_PROYECTO.md](ESTRUCTURA_PROYECTO.md) para ver el árbol completo y saber qué carpetas técnicas no conviene mover.

### 0. Categorías del club y carpetas

La aplicación incluye cinco categorías fijas: **Infantil, Cadete, Juvenil, Aficionado y Femenino**. Al arrancar crea automáticamente este espacio local:

```text
club_data\equipos\<categoria>\videos
club_data\equipos\<categoria>\frames
club_data\equipos\<categoria>\datasets
club_data\equipos\<categoria>\modelos
club_data\equipos\<categoria>\analisis
club_data\entrenamiento\combinado\
```

En la barra lateral selecciona **Categoría del vídeo** antes de cargarlo. Las cargas desde el navegador se guardan en la carpeta `videos` de esa categoría; los vídeos seleccionados mediante una ruta local no se duplican, pero sus cachés, correcciones, calibraciones, CSV, JSON y MP4 se guardan en `analisis` de la categoría elegida.

Para crear la estructura manualmente:

```powershell
python -m scripts.init_club_workspace
```

La opción recomendada para entrenar es un detector común con frames de los cinco equipos. La categoría organiza la procedencia de los datos; no se convierte en una clase del detector. Si más adelante aparece un sexto equipo, créalo desde **Añadir otra categoría**.

## Guía de uso

### 1. Elegir un vídeo

Hay dos opciones:

- **Carga un vídeo horizontal**: admite hasta 4096 MB.
- **Ruta local**: recomendada para partidos de varios GB, porque evita copiar el archivo al navegador.

Los vídeos cargados se guardan en `club_data\equipos\<categoria>\videos`. La ruta local es válida para un archivo externo y evita duplicar varios GB.

MP4 se sirve directamente. MOV, AVI y MKV se convierten una sola vez a una copia H.264 compatible con el reproductor web.

Para obtener mejores resultados:

- cámara elevada y estable;
- plano horizontal;
- buena parte del terreno visible;
- resolución 1080p;
- pocos cortes de cámara;
- equipaciones visualmente distintas.

### 2. Elegir modelo y GPU

El catálogo único de modelos está en:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights
```

La aplicación solo muestra en el desplegable los `.pt` de esa carpeta. El modelo base se llama `BASE_yolo11n.pt`; los modelos entrenados siguen la convención `DATASET_vN_yolo11n_best.pt` y `DATASET_vN_yolo11n_last.pt`. `best` es el recomendado para analizar vídeos y `last` sirve como referencia de la última época.

`BASE_yolo11n.pt` sirve como referencia, pero es un detector genérico de personas. Para análisis fiable usa un `.pt` entrenado con imágenes parecidas a las de tu club.

En **Dispositivo de inferencia**:

- `auto`: usa CUDA si está disponible;
- `cuda`: solicita la GPU;
- `cpu`: fuerza el procesador.

La barra lateral muestra el modelo de GPU, memoria y versión CUDA. Si aparece `+cpu`, instala `requirements-cuda.txt`.

### 3. Configurar el análisis

- **Confianza mínima**: empieza por `0.25–0.35`. El interrogante explica que bajarla detecta más jugadores, pero también más público; subirla elimina falsos positivos, pero puede perder jugadores lejanos.
- **Procesar 1 de cada N frames**: `1` analiza todos los frames; `2` analiza uno de cada dos y suele ser un buen equilibrio; valores altos aceleran, pero pueden perder apariciones breves. El modelo no se ejecuta durante la reproducción.
- **Máximo de segundos**: usa `5` o `30` en pruebas; `0` procesa el vídeo completo.
- **Guiar la separación por color**: elige un color representativo de cada camiseta. Por ejemplo, Equipo A blanco y Equipo B verde. Los nombres Azul/Rojo son solo el estilo de la interfaz.
- **Formación**: usa automática, `4-3-3`, `4-2-3-1`, `4-4-2` o el modo manual basado en correcciones. La automática agrupa los números tácticos en tres bandas estables según su profundidad orientada respecto a la dirección de ataque.
- **Dirección de ataque**: indica la portería hacia la que ataca cada equipo.
- **Cambiar porterías tras el descanso**: activa el cambio de orientación e indica el segundo del descanso.
- **Intercambiar Azul/Rojo**: corrige visualmente los grupos si aparecen invertidos.

Los controles están dentro de un formulario. Puedes cambiar varios valores sin que la pantalla se bloquee ni ejecute el modelo. Pulsa **Preparar cambios** y, cuando hayas terminado, **Reanalizar con los cambios preparados**. El último análisis válido permanece visible hasta que termine el nuevo.

No crees clases `equipo_1` y `equipo_2` en Roboflow: los rivales y colores cambian en cada partido. Mantén las clases de objetos (`player`, `goalkeeper`, `referee`, `assistant_referee`, `ball`) y deja la separación de equipaciones a esta fase posterior.

### 4. Calibrar el campo

Las distancias se ocultan hasta tener una calibración válida.

#### Automática

Activa **Intentar calibración automática**. Solo se acepta cuando el primer frame contiene un contorno completo del terreno con confianza suficiente. Si la calidad es baja, no inventa una transformación y solicita calibración manual.

#### Manual

Abre **Calibración manual guiada** para ver un frame del vídeo y editar una tabla de correspondencias. Cada fila relaciona un punto de imagen `(x_px, y_px)` con un punto conocido del campo `(x_campo_m, y_campo_m)`. Se admiten cuatro o más referencias y cuantas más referencias fiables se usen, más estable será el ajuste.

Como modo rápido, introduce cuatro puntos de imagen en orden:

1. esquina superior izquierda;
2. esquina superior derecha;
3. esquina inferior derecha;
4. esquina inferior izquierda.

Ejemplo para un frame 1920×1080:

```json
[[230,170],[1690,170],[1870,900],[70,900]]
```

Pulsa **Guardar calibración para este vídeo**. Se almacena en:

```text
club_data\equipos\<categoria>\analisis\<nombre_video>\calibracion_<identificador>.json
```

La aplicación la vuelve a cargar al seleccionar el mismo archivo.

La interfaz muestra la calidad de la calibración. Una calibración válida permite proyectar también sobre el vídeo los extremos de líneas de fondo, laterales y puntos manuales.

### 5. Analizar

Pulsa **Analizar vídeo** o **Reanalizar con los cambios preparados**. El pipeline:

1. abre el vídeo una vez;
2. detecta con YOLO;
3. sigue objetos con `Supervision.ByteTrack`;
4. usa el centro inferior de la caja como contacto con el césped;
5. agrupa equipaciones por color, conservando también camisetas blancas;
6. separa los porteros del agrupamiento de camisetas y los asigna por la portería defendida;
7. elimina cajas muy solapadas incluso si pertenecen a clases distintas;
8. conserva como máximo 11 jugadores visibles por equipo;
9. asigna números tácticos únicos del 1 al 11;
10. reserva el número 1 para el portero;
11. asigna roles según formación, dirección y posición;
12. transforma posiciones al campo y guarda los resultados por frame.

La aplicación nunca añade puntos ficticios para completar once. Si un jugador está fuera de plano, no aparece.

El resultado queda en `.analysis_cache\<categoria>\<clave>`. Si se repiten vídeo, modelo, categoría y configuración, el modelo no vuelve a ejecutarse.

### 6. Vídeo interactivo

La primera pestaña ofrece:

- reproducir y pausar;
- barra temporal para ir a cualquier segundo analizado;
- avanzar o retroceder un frame;
- velocidades `0,5×`, `1×`, `2×` y `4×`;
- activar o desactivar cajas, números, roles y mapa;
- activar por separado la línea defensiva, la de medios y la de ataque;
- líneas separadas por equipo y rol;
- selección clicable en vídeo y mapa;
- información de equipo, número, rol, ID interno, confianza y posición;
- medición jugador-jugador, jugador-línea de fondo, jugador-línea lateral, jugador-punto manual y entre líneas tácticas;
- congelación de una medición mientras el vídeo sigue reproduciéndose;
- **Distancia estimada** actualizada durante la reproducción cuando hay calibración.

Las anotaciones se dibujan en Canvas sobre el vídeo original. Mover la barra del reproductor no vuelve a ejecutar YOLO.
Si el vídeo continúa más allá del intervalo procesado, desaparecen las anotaciones: nunca se conserva artificialmente el último estado conocido.

### 7. Mapa 2D

El campo completo se adapta al ancho disponible. Muestra:

- jugadores visibles;
- números 1–11 independientes por equipo;
- líneas de defensa, centro del campo y delantera;
- reproducción, pausa, velocidad y barra temporal;
- selección sincronizada dentro de la propia vista;
- mapas de calor relativos.

Una detección reciente puede mantenerse unos pocos frames con opacidad baja para una oclusión breve. Después desaparece.

### 8. Corregir equipo, número, rol o identidad

En **Correcciones**:

1. selecciona el track;
2. asigna Azul o Rojo;
3. asigna un número del 1 al 11;
4. marca portero si corresponde;
5. elige el rol;
6. opcionalmente fusiona el track con otro;
7. bloquea la asignación;
8. guarda y vuelve a analizar.

La pestaña **Correcciones** incluye un frame seleccionable: mueve el instante y haz clic en la caja o etiqueta del jugador. El track seleccionado se carga directamente en el formulario de equipo, número y rol. Al guardar, la corrección se conserva para todo el vídeo y puedes descargar `ejemplos_roles_corregidos.csv`.

Estas correcciones no vuelven a entrenar YOLO, porque los roles tácticos no son clases del detector. Sí se utilizan inmediatamente en la asignación de roles y líneas tras volver a analizar, y el CSV queda preparado para un futuro clasificador táctico separado.

No se permite repetir un número bloqueado dentro del mismo equipo. Las correcciones se guardan en:

```text
club_data\equipos\<categoria>\analisis\<nombre_video>\correcciones_<identificador>.json
```

### 9. Líneas tácticas

Las líneas:

- nunca conectan equipos distintos;
- nunca conectan roles distintos;
- se ordenan por la anchura real del campo (`y_m`), no por la X de la imagen;
- necesitan al menos dos jugadores visibles y confianza suficiente;
- usan la mediana de profundidad para reducir el efecto de una carrera aislada.

Las separaciones numéricas solo aparecen con calibración válida y se etiquetan como estimadas.

Los roles y las líneas tácticas no necesitan una calibración métrica: se calculan con las coordenadas relativas del campo. Si no aparecen, selecciona una formación (`4-3-3`, `4-2-3-1` o `4-4-2`), indica la dirección de ataque de cada equipo, pulsa **Analizar vídeo** de nuevo y activa **Roles**, **Defensa**, **Medios** y **Ataque** en el reproductor. La calibración solo es necesaria para mostrar distancias en metros.

### 10. Mapas de calor

En **Datos / exportación**:

1. selecciona un jugador, equipo, rol o todos;
2. elige un intervalo temporal y, opcionalmente, una zona del balón;
3. decide si quieres normalizar por tiempo visible;
4. pulsa **Generar PNG de mapa de calor**;
5. descarga el PNG y sus datos.

Solo se emplean posiciones métricas calibradas, visibles, dentro del campo y por encima del umbral de confianza. Se guardan `mapa_calor.png`, `mapa_calor_datos.csv` y `mapa_calor_matriz.csv`.

### 11. Balón y filtros por zona

La detección del balón es secundaria. Si el modelo lo detecta con confianza, la aplicación clasifica su zona en izquierda, centro o derecha. Si no es fiable, abre **Balón** y añade intervalos manuales sin inventar coordenadas.

Los intervalos se pueden descargar como `zonas_balon.csv` y usar para filtrar mapas de calor.

### 12. Generar el MP4 anotado

Pulsa **Generar vídeo anotado**. La tarea se ejecuta en segundo plano: la página ya no queda oscurecida y puedes seguir usando otras pestañas.

El estado muestra desde el principio la ruta final:

```text
club_data\equipos\<categoria>\analisis\<nombre_video>_<config>\<nombre_video>_anotado.mp4
```

Al terminar aparecen:

- reproductor del MP4;
- botón **Abrir carpeta del vídeo**;
- descarga directa cuando el archivo no supera 500 MB.

El archivo pequeño que antes podía quedar en `%TEMP%\futbol_2d_outputs` era una exportación interrumpida; las nuevas exportaciones no se guardan allí.

## Archivos exportados

Cada análisis crea una carpeta bajo `club_data\equipos\<categoria>\analisis` con:

- `posiciones.csv`;
- `resumen_jugadores.csv`;
- `mediciones_lineas.csv`;
- `mediciones.csv`;
- `analisis.json`;
- `mapa_calor.png`;
- `mapa_calor_datos.csv`;
- `mapa_calor_matriz.csv`;
- `zonas_balon_<identificador>.json` cuando se guardan intervalos manuales;
- `<vídeo>_anotado.mp4`;
- calibración y correcciones persistentes.

`posiciones.csv` incluye frame, tiempo, ID interno, equipo, número, rol, caja, contacto con el césped, coordenadas de campo, confianza y estado `visible`, `interpolated` u `out_of_frame`. Las filas fuera de plano no contienen coordenadas inventadas.
`zonas_balon.csv` se entrega mediante el botón de descarga del navegador.

## Arquitectura

```text
app.py                              Interfaz Streamlit
football_analytics/pipeline.py      YOLO, Supervision y procesamiento
football_analytics/club.py          Categorías y carpetas del club
football_analytics/assignments.py   Plantilla visible, números y suavizado
football_analytics/config.py        Valores predeterminados del campo y análisis
football_analytics/corrections.py   Correcciones persistentes
football_analytics/geometry.py      Homografía y calibración automática/manual
football_analytics/tactics.py       Roles, orden lateral y líneas
football_analytics/measurements.py  Distancias calibradas
football_analytics/interactive_video.py  Reproductor Canvas
football_analytics/animated_pitch.py     Mapa 2D animado
football_analytics/manual_annotation.py  Anotador Canvas y etiquetas YOLO
football_analytics/heatmaps.py      Mapas de calor y PNG
football_analytics/ball_zones.py    Balón detectado e intervalos manuales
football_analytics/video_overlay.py MP4 anotado
football_analytics/jobs.py          Exportación en segundo plano
football_analytics/logging_config.py Logs locales
football_analytics/storage.py       Caché, rutas y exportaciones
scripts/init_club_workspace.py      Crea las cinco categorías y sus carpetas
scripts/prepare_combined_frames.py  Reúne frames de todas las categorías
scripts/train_model.py              Repite el entrenamiento local con CUDA
```

## Entrenar un modelo en Roboflow

Consulta la guía detallada y adaptada a este proyecto:

[GUIA_ENTRENAMIENTO_MODELO.md](GUIA_ENTRENAMIENTO_MODELO.md)

### Recoger y etiquetar

1. Guarda cada vídeo en la carpeta de su categoría.
2. Extrae frames variados: sol, sombra, lluvia, planos abiertos, oclusiones y equipaciones diferentes.
3. Ejecuta `python -m scripts.prepare_combined_frames` para reunir frames de las cinco categorías.
4. Sube los frames combinados a Roboflow.
5. Etiqueta como mínimo `player`, `goalkeeper`, `referee` y `ball`.
6. Incluye ejemplos negativos de banquillos, público y técnicos.
7. Divide por partidos, no por frames contiguos, para evitar fuga entre entrenamiento y validación.

También puedes abrir **Anotación manual para entrenar tu modelo** después de seleccionar un vídeo. Elige un segundo, arrastra una caja sobre cada persona, selecciona la clase y descarga la imagen junto al `.txt` YOLO. Copia la imagen en `club_data\equipos\<categoria>\frames` y el `.txt` en `club_data\equipos\<categoria>\datasets` o súbelos directamente a Roboflow. El selector Azul/Rojo se guarda como metadato orientativo: no conviertas los equipos en clases del detector, porque la aplicación los agrupa después por el color de la camiseta.

Empieza con varios miles de jugadores etiquetados. La diversidad importa más que extraer muchos frames casi idénticos.

### Entrenar

Exporta en formato Ultralytics YOLO. Puedes cargar la clave privada únicamente en la sesión actual de PowerShell; si no lo haces, el script la solicitará de forma oculta antes de entrenar y no la guardará:

```powershell
$env:ROBOFLOW_API_KEY = "TU_CLAVE_PRIVADA"
python -m scripts.train_model --data "C:\ruta\dataset\data.yaml" --version v2 --device 0 --epochs 100 --imgsz 960 --batch 8
```

Con 10 GB de VRAM, `imgsz=960` y `batch=8` son un punto de partida validado en esta máquina. El script usa el mejor modelo anterior como inicio, publica los pesos versionados y sube automáticamente el nuevo `BEST` a la versión correspondiente de Roboflow para Label Assist. La comprobación de clave, workspace, proyecto y versión se realiza antes de gastar tiempo de GPU. Si falta memoria, reduce `imgsz` o `batch`.

La subida es obligatoria por defecto. Solo para una prueba deliberadamente desconectada se puede utilizar `--skip-roboflow-upload`; el modelo quedará local hasta ejecutar después el script de subida manual.

El script del proyecto publica el mejor peso y el último peso directamente en la carpeta central:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_vN_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_vN_yolo11n_last.pt
```

Selecciona `DATASET_vN_yolo11n_best.pt` en el desplegable **Modelo YOLO / Roboflow**. Solo se muestran los `.pt` de la carpeta central; para añadir un peso nuevo, cópialo allí y reinicia la aplicación.

### Subida automática y reintento manual en Roboflow

Cada entrenamiento nuevo invoca automáticamente `scripts/upload_model_to_roboflow.py` sobre el checkpoint `BEST`. El estado `uploading`, `uploaded` o `failed` queda registrado en `model_registry.json` sin guardar la API key. El comando manual sirve para reintentar una subida interrumpida y solicita la clave de forma oculta si no existe en la sesión.

El SDK de Roboflow documenta Python `<3.13`, por lo que no conviene instalarlo en el entorno principal actual de la aplicación (Python 3.13). Crea un entorno separado con Python 3.12:

```powershell
py -3.12 -m venv .venv-roboflow
.\.venv-roboflow\Scripts\python.exe -m pip install -r requirements-roboflow.txt
$env:ROBOFLOW_API_KEY = "TU_CLAVE_PRIVADA"
```

Este entorno mínimo solo necesita el SDK de Roboflow para subir el peso; el script no carga el pipeline de análisis ni requiere `pandas`, `supervision` u OpenCV.

El script obtiene automáticamente del `data.yaml` el workspace, el proyecto y la versión del dataset. Puedes comprobar el modelo más nuevo sin subir nada:

```powershell
.\.venv-roboflow\Scripts\python.exe -m scripts.upload_model_to_roboflow --dry-run --allow-unsupported
```

Los modelos V1, V2 y V3 actuales fueron entrenados con Ultralytics 8.4.108. La documentación de Roboflow indica que YOLO11 debe entrenarse con `ultralytics<=8.3.40`; el flujo automático utiliza `--allow-unsupported` para intentar su publicación y registra claramente cualquier rechazo.

```powershell
py -3.12 -m venv .venv-roboflow-training
.\.venv-roboflow-training\Scripts\python.exe -m pip install -r requirements-roboflow-training.txt
.\.venv-roboflow-training\Scripts\python.exe -m scripts.train_model --data "C:\ruta\dataset_combinado_v2\data.yaml" --version v2 --device 0
```

Para reintentar manualmente la subida de V3:

```powershell
.\.venv-roboflow\Scripts\python.exe -m scripts.upload_model_to_roboflow `
  --model ".\club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v3_yolo11n_best.pt" `
  --allow-unsupported
```

En Roboflow abre **Annotate**, pulsa la varita de **Label Assist**, selecciona el modelo en **Your Models** y marca las clases (`player`, `goalkeeper`, `referee`, `assistant_referee` y `ball`). El modelo propondrá las cajas automáticamente; revísalas antes de aprobarlas. Para probar V1 o V2 puedes añadir `--allow-unsupported`, aunque Roboflow puede rechazarlo por la versión de Ultralytics.

### Modelo entrenado actualmente

La primera versión del detector ya está entrenada con el ZIP recibido usando la RTX 3080 mediante CUDA:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v1_yolo11n_best.pt
```

El entrenamiento utilizó 23 imágenes, `BASE_yolo11n.pt`, 100 épocas, `imgsz=960`, `batch=8` y `device=0`. Para entrenar una nueva versión:

```powershell
python -m scripts.train_model --data "C:\ruta\al\dataset_v2\data.yaml" --version v2 --device 0 --epochs 100 --imgsz 960 --batch 8
```

Si no indicas `--base-model`, el script usa automáticamente el `best` de la versión entrenada más reciente. Añade al dataset combinado las imágenes antiguas y las nuevas: así se hace fine-tuning con más datos y se evita que el modelo olvide casos anteriores. No se usa `resume=True`, porque eso reanudaría una ejecución concreta; se inicializa un nuevo entrenamiento desde los pesos anteriores. Para reiniciar deliberadamente desde cero, indica como origen `BASE_yolo11n.pt`.

Validación independiente sobre las 3 imágenes de prueba: precisión `0,912`, recall `0,327` y `mAP50 0,421`. Es un modelo inicial; hacen falta más imágenes para usarlo en un partido completo.

### Segunda versión entrenada

El ZIP V2 se ha descomprimido en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v2-v2.yolov11
```

Incluye 55 imágenes y conserva las 33 imágenes de V1 más 22 nuevas. Se normalizó la clase `goolkeaper` del YAML a `goalkeeper` para mantener la compatibilidad con la aplicación. V2 se entrenó mediante fine-tuning desde `DATASET_v1_yolo11n_best.pt`, en la RTX 3080 (`device=0`), durante 100 épocas, con `imgsz=960` y `batch=8`.

Los pesos disponibles son:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v2_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v2_yolo11n_last.pt
```

En la validación V2, `DATASET_v2_yolo11n_best.pt` obtuvo mAP50 `0,656`, frente a `0,225` de V1 sobre las mismas imágenes. Es una validación pequeña; hay que seguir probando con vídeos reales del club antes de considerar el modelo definitivo.

### Tercera versión entrenada

El ZIP V3 se ha descomprimido en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v3-v3.yolov11
```

Contiene 91 imágenes: las 55 de V2 y 36 nuevas. El YAML original traía seis clases porque incluía `goolkeaper` además de `goalkeeper`; se normalizó a las cinco clases del proyecto y se remapearon las etiquetas antes de entrenar. No había cajas duplicadas en las anotaciones (`IoU >= 0,98`: 0 pares).

V3 se entrenó mediante fine-tuning desde `DATASET_v2_yolo11n_best.pt`, en la RTX 3080 (`device=0`), durante 100 épocas, con `imgsz=960` y `batch=8`.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v3_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v3_yolo11n_last.pt
```

En las mismas 18 imágenes de validación V3, V2 obtuvo mAP50 `0,471` y V3 `0,789`. La aplicación ya muestra V3 en el desplegable.

### Cuarta versión entrenada

El ZIP V4 se ha preparado en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v4-v4.yolov11
```

Contiene 152 imágenes únicas: 91 heredadas de V3 y 61 nuevas. No hay imágenes duplicadas ni pares de cajas de la misma clase prácticamente idénticos (`IoU >= 0,95`). Las clases `goalkeeper` y `goolkeaper` del ZIP se han fusionado antes de entrenar en la clase canónica `goalkeeper`; el dataset final contiene cinco clases y 3.684 cajas.

V4 se entrenó mediante fine-tuning desde `DATASET_v3_yolo11n_best.pt` con la RTX 3080 y CUDA, durante 100 épocas, con `imgsz=960` y `batch=8`.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v4_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v4_yolo11n_last.pt
```

Sobre las mismas 30 imágenes de validación V4, V3 obtuvo precisión `0,730`, recall `0,650`, mAP50 `0,682` y mAP50-95 `0,295`; V4 obtuvo precisión `0,856`, recall `0,689`, mAP50 `0,748` y mAP50-95 `0,324`. V4 está registrado en el desplegable de la aplicación y su `best` se subió correctamente al proyecto `futbol-club-deteccion`, versión 4, para utilizarlo con Label Assist.

Como regla práctica mientras el dataset siga siendo pequeño, crea una nueva versión cada 60–100 imágenes nuevas, revisadas y variadas. Las 61 imágenes añadidas en V4 justifican este entrenamiento porque aumentan el dataset un 67 %. No cuentes el JPG y su TXT como dos archivos: forman una única muestra etiquetada. Si 30–50 imágenes corrigen un fallo concreto importante, puede adelantarse el entrenamiento. Cuando haya más de 500 imágenes, suele ser más eficiente agrupar 100–200 imágenes nuevas por versión. Evita lotes formados por frames casi iguales y conserva siempre un conjunto de prueba fijo.

### Quinta versión entrenada

V5 contiene 250 imágenes únicas y 6.134 cajas: las 152 imágenes de V4 más 98 procedentes de un vídeo nuevo. Roboflow repartió las imágenes nuevas entre entrenamiento (54), validación (31) y prueba (13). Se normalizó de nuevo `goolkeaper` a `goalkeeper`; no se detectaron imágenes ni cajas duplicadas.

V5 se entrenó mediante fine-tuning desde `DATASET_v4_yolo11n_best.pt` con la RTX 3080. La parada temprana terminó el proceso en la época 67 al no mejorar durante 30 épocas y conservó como `best` el checkpoint de la época 37.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v5_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v5_yolo11n_last.pt
```

La comparación V4/V5 es mixta. Sobre las mismas 75 imágenes de validación V5, V5 mejora mAP50 de `0,598` a `0,638`, recall de `0,545` a `0,588` y mAP50-95 de `0,258` a `0,263`. Sobre las 50 imágenes de prueba, mAP50 mejora ligeramente de `0,614` a `0,623`, pero recall baja de `0,567` a `0,556` y mAP50-95 de `0,287` a `0,273`. V5 aprende mejor varios casos nuevos, especialmente jugadores y porteros, pero todavía no es una mejora uniforme sobre V4. V4 se conserva para comparaciones.

### Sexta versión entrenada

V6 contiene 311 imágenes únicas y 7.666 cajas: conserva las 250 imágenes de V5 e incorpora 61 nuevas. El ZIP se normalizó a las cinco clases canónicas, fusionando `goolkeaper` con `goalkeeper`, y no contiene imágenes ni cajas duplicadas.

V6 se entrenó mediante fine-tuning desde `DATASET_v5_yolo11n_best.pt` con una configuración conservadora para la RTX 3080 de 10 GB: `imgsz=960`, `batch=4`, `workers=0`, `cache=False` y 100 épocas. El proceso terminó sin errores de memoria; el entrenamiento del modelo utilizó aproximadamente 1,8 GB de VRAM y el uso total observado del sistema se mantuvo alrededor de 5,4 GB.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v6_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v6_yolo11n_last.pt
```

Comparado con V5 sobre las mismas imágenes V6, V6 aumenta el recall de `0,603` a `0,658` en validación y de `0,550` a `0,629` en prueba. También mejora mAP50 de prueba de `0,621` a `0,656`. En los jugadores de prueba, el recall sube de `0,610` a `0,708`; en porteros, de `0,703` a `0,823`; y en árbitros, de `0,621` a `0,780`. La precisión global baja de `0,812` a `0,750`, por lo que encuentra más personas a cambio de generar algunas cajas falsas adicionales. El balón continúa siendo la clase más débil.

### Séptima versión entrenada

V7 contiene 588 imágenes únicas y 14.810 cajas: conserva las 311 imágenes de V6 e incorpora 277 nuevas. No contiene imágenes ni cajas duplicadas. Roboflow ya exporta directamente las cinco clases canónicas y la clase errónea `goolkeaper` ha desaparecido.

V7 se entrenó mediante fine-tuning desde `DATASET_v6_yolo11n_best.pt` con `imgsz=960`, `batch=16`, `workers=0`, `cache=False` y CUDA en la RTX 3080 de 10 GB. El uso total observado permaneció alrededor de 6,2 GB. La parada temprana terminó en la época 95 y conservó el mejor checkpoint de la época 65.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v7_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v7_yolo11n_last.pt
```

Sobre las mismas 55 imágenes de prueba V7, V7 mejora mAP50 de `0,592` a `0,630` y mAP50-95 de `0,310` a `0,320`, manteniendo la precisión global en `0,895`. Para `player`, mAP50 sube de `0,726` a `0,774`, recall de `0,647` a `0,675` y mAP50-95 de `0,325` a `0,362`. También mejoran árbitros y linieres. El recall global baja ligeramente de `0,554` a `0,542` debido principalmente a que `goalkeeper` cae de `0,770` a `0,590`; el balón continúa siendo insuficiente.

### Validar

Antes de usar métricas tácticas revisa:

- falsos positivos en público y banquillos;
- detecciones lejanas;
- confusión árbitro/jugador;
- cambios de identidad en cruces;
- porteros con equipación distinta;
- partidos no incluidos en el entrenamiento.

## Pruebas

Pruebas unitarias:

```powershell
python -m pytest -q
```

Resultado validado en este proyecto:

```text
42 passed
```

Flujo real con un vídeo:

```powershell
python -m scripts.smoke_test "C:\ruta\partido.mp4" --team juvenil --seconds 30 --device cuda --render-seconds 30 --calibration '[[230,170],[1690,170],[1870,900],[70,900]]' --include-map
```

La validación completa realizada con el vídeo de muestra procesó 750 frames en CUDA, mantuvo un máximo de 11 jugadores por equipo, no produjo números duplicados y generó un MP4 H.264 de 30 segundos.

## Limitaciones conocidas

- `BASE_yolo11n.pt` no es un modelo de fútbol: un detector entrenado es imprescindible para producción.
- ByteTrack puede fragmentar identidades tras oclusiones largas, movimientos bruscos de cámara o cortes; usa **Fusionar tracks** y bloquea las correcciones importantes.
- La calibración automática es deliberadamente conservadora y suele requerir que se vea el campo completo.
- La clasificación de roles y formaciones es heurística; debe revisarse y puede bloquearse manualmente.
- La calibración guiada introduce correspondencias en una tabla: hay que identificar manualmente cuatro referencias reales del terreno.
- El anotador local es una herramienta avanzada para casos puntuales. Para etiquetar lotes o vídeos completos se recomienda Roboflow con Label Assist.
- El MP4 se convierte a H.264 y conserva el audio original cuando la fuente lo contiene.
- El balón solo aparece cuando el modelo lo detecta con confianza; nunca se inventa su posición.
- Las distancias, velocidades y recorridos son estimaciones y dependen de la homografía y del tracking.
