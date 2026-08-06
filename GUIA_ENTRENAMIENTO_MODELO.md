# Guía para entrenar el detector con vídeos del club

Esta guía explica cómo crear en Roboflow un dataset propio, entrenar localmente un modelo Ultralytics YOLO con la RTX 3080 y conectarlo a Fútbol 2D.

## Cómo organizar los cinco equipos del club

La aplicación distingue entre dos conceptos:

- **Categoría del club**: Infantil, Cadete, Juvenil, Aficionado o Femenino. Sirve para organizar vídeos, correcciones, caché y exportaciones.
- **Equipo dentro del partido**: Azul y Rojo. Sigue siendo la clasificación táctica de los dos conjuntos que aparecen en el vídeo.

Al iniciar la aplicación se crean automáticamente estas carpetas:

```text
club_data\
├── equipos\
│   ├── infantil\
│   │   ├── videos\       # vídeos originales de esta categoría
│   │   ├── frames\       # frames extraídos antes de etiquetar
│   │   ├── datasets\     # exportaciones propias de esta categoría
│   │   ├── modelos\      # modelos específicos, si algún día hacen falta
│   │   └── analisis\     # MP4, JSON, CSV, calibraciones y correcciones
│   ├── cadete\
│   ├── juvenil\
│   ├── aficionado\
│   └── femenino\
└── entrenamiento\
    └── combinado\
        ├── frames\       # frames reunidos de todas las categorías
        ├── dataset\      # ZIP/exportación YOLO de Roboflow
        ├── modelos\      # material auxiliar; no es el catálogo de la app
        ├── runs\         # pesos publicados y resultados de Ultralytics
        ├── exports\
        └── manifests\
```

Puedes crear la estructura sin abrir la interfaz:

```powershell
cd C:\Users\rober\Documents\Futbol
.\.venv\Scripts\Activate.ps1
python -m scripts.init_club_workspace
```

Selecciona la categoría correcta en **Categoría del vídeo** antes de cargarlo. Los vídeos cargados desde el navegador se guardan dentro de `club_data\equipos\<categoria>\videos`. Si usas una ruta local para no duplicar un partido de varios GB, el archivo puede permanecer en su ubicación original, pero la caché y todos los resultados se guardan en la carpeta de la categoría seleccionada.

La primera recomendación es entrenar **un detector común con datos de los cinco equipos**, no cinco modelos separados. El detector aprende clases visuales (`player`, `goalkeeper`, `referee`, `assistant_referee`, `ball`), no la categoría del club. Mezclar Infantil, Cadete, Juvenil, Aficionado y Femenino aporta más variedad de estaturas, equipaciones, campos e iluminación y suele hacerlo más útil en vídeos nuevos.

Solo tendría sentido un ajuste específico por categoría si, después de validar el modelo común, una categoría mantiene errores claramente distintos —por ejemplo, una cámara, equipación o competición con características muy diferentes—. En ese caso se conserva el dataset combinado y el peso final se publica igualmente en el catálogo central con otra versión (`DATASET_vN_...`); la aplicación no selecciona pesos desde las carpetas individuales.

Si aparece un sexto equipo, crea una categoría desde la barra lateral con **Añadir otra categoría**. El sistema generará la misma estructura y la incluirá al reunir frames para el entrenamiento combinado.

## Qué debe aprender el modelo

El modelo detecta objetos. La aplicación se ocupa posteriormente del tracking, los equipos, los números tácticos, los roles y el mapa 2D.

Usa exactamente estas clases:

| Clase | Qué debes etiquetar |
|---|---|
| `player` | Jugadores de campo de los dos equipos |
| `goalkeeper` | Porteros, aunque lleven una equipación parecida a la del árbitro |
| `referee` | Árbitro principal |
| `assistant_referee` | Linieres |
| `ball` | Balón visible con suficiente claridad |

No crees clases como `blue_team`, `red_team`, nombres de jugadores, dorsal, defensa o delantero. Esos datos cambian entre partidos y los calcula o corrige la aplicación.

Si el balón consume demasiado tiempo de etiquetado, empieza sin él. La detección de jugadores es prioritaria.

## Fase 1: grabar material útil

Intenta mantener condiciones parecidas a las del uso real:

- cámara elevada, horizontal y estable;
- vídeo 1080p o superior;
- plano suficientemente abierto;
- partido completo, entrenamientos y amistosos;
- distintas equipaciones, campos, horas, sombras y condiciones meteorológicas;
- primeros planos, planos muy abiertos y jugadores parcialmente ocultos;
- imágenes con banquillo, técnicos, público, recogepelotas y entradas al campo.

Estas últimas imágenes enseñan al modelo qué personas no son jugadores.

Para la primera versión, intenta reunir:

- entre 6 y 10 vídeos diferentes;
- entre 1.500 y 3.000 frames etiquetados;
- al menos 10.000 cajas de jugadores;
- varios cientos de ejemplos de porteros y árbitros;
- tantos ejemplos de balón como puedas etiquetar correctamente.

No extraigas todos los frames. Veinte imágenes casi iguales aportan mucho menos que veinte situaciones distintas.

## Fase 2: crear el proyecto en Roboflow

1. Crea un Workspace y un proyecto nuevo.
2. Selecciona **Object Detection**.
3. Usa un nombre como `futbol-club-deteccion`.
4. Configura las cinco clases indicadas anteriormente.
5. Comprueba la privacidad antes de subir imágenes de menores. En determinados planes públicos, el dataset puede quedar visible públicamente.

Roboflow organiza el trabajo como:

```text
Workspace → Project → Dataset Version → Model
```

Cada versión del dataset es una fotografía inmutable. Conserva las versiones para poder comparar entrenamientos.

## Fase 3: extraer o subir frames

### Opción A: subir vídeos a Roboflow

Roboflow permite subir MOV y MP4 desde la web y elegir la frecuencia de muestreo.

Empieza con:

- un frame cada 2–5 segundos en partidos largos;
- muestreo más frecuente en jugadas con oclusiones, saques de esquina o planos difíciles;
- clips separados cuando el partido ocupe varios GB.

No uses 25 frames por segundo: produciría miles de imágenes prácticamente idénticas.

### Opción B: extraer frames localmente

El proyecto ya incluye FFmpeg mediante `imageio-ffmpeg`. En PowerShell:

```powershell
cd C:\Users\rober\Documents\Futbol
.\.venv\Scripts\Activate.ps1

$team = "juvenil"
$ffmpeg = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
New-Item -ItemType Directory -Force ".\club_data\equipos\$team\frames\partido_01"
& $ffmpeg -i ".\club_data\equipos\$team\videos\partido_01.mp4" -vf "fps=1/3" -q:v 2 ".\club_data\equipos\$team\frames\partido_01\frame_%06d.jpg"
```

`fps=1/3` significa un frame cada tres segundos. Repite el proceso en distintos vídeos.

Cuando hayas extraído frames de varias categorías, reúnelos en la zona de entrenamiento común:

```powershell
python -m scripts.prepare_combined_frames
```

El script copia los frames y conserva los originales. Escribe el origen y la categoría en `club_data\entrenamiento\combinado\manifests\frames_combinados.csv`. Después sube la carpeta `club_data\entrenamiento\combinado\frames` a Roboflow y etiqueta allí el dataset común.

### Anotador manual incluido en la aplicación

Si quieres ayudar tú mismo al modelo, carga un vídeo, abre **Anotación manual para entrenar tu modelo**, elige el segundo del frame y arrastra una caja sobre cada objeto. Puedes deshacer, borrar y descargar tres archivos:

- `...jpg`: el frame usado;
- `...txt`: cajas en formato YOLO normalizado;
- `...json`: las mismas cajas con clase, equipo y segundo como referencia.

En un dataset YOLO, pon la imagen en `images\train` y el `.txt` en `labels\train`, manteniendo exactamente el mismo nombre base; también puedes subir ambos a Roboflow. Las clases exportadas son `player`, `goalkeeper`, `referee`, `assistant_referee` y `ball`, en ese orden. El color **Azul/Rojo no es una clase**: se conserva como metadato para revisar el trabajo, mientras que el programa asigna el equipo posteriormente.

Empieza anotando entre 10 y 20 frames variados por vídeo. Incluye jugadores lejanos, ocluidos, porteros y escenas con público o banquillo; en estas últimas no dibujes cajas sobre las personas que no estén jugando. Revisa que cada jugador visible tenga una caja antes de descargar el frame.

Sube menos de 1.000 imágenes mediante la web. Para lotes mayores puedes usar la CLI de Roboflow:

```powershell
python -m pip install roboflow
roboflow import -w TU_WORKSPACE -p TU_PROYECTO .\club_data\entrenamiento\combinado\frames
```

## Fase 4: etiquetar correctamente

### Reglas de las cajas

- Ajusta la caja al cuerpo completo visible.
- Incluye cabeza y pies cuando estén dentro de la imagen.
- Si una parte está oculta, encierra la extensión razonable del cuerpo, sin ocupar grandes zonas vacías.
- Etiqueta también jugadores pequeños y lejanos si una persona puede reconocerlos.
- No etiquetes reflejos, fotografías publicitarias ni personas del público.
- No etiquetes entrenadores o suplentes como `player`.
- Etiqueta al portero siempre como `goalkeeper`.
- El balón debe tener una caja pequeña y ajustada; no etiquetes algo si no puedes asegurar que es el balón.
- Etiqueta todas las apariciones de las clases elegidas en cada frame. Dejar jugadores sin etiquetar enseña al modelo que esos jugadores son fondo.

### Frames negativos

Incluye algunas imágenes donde no haya jugadores válidos o aparezcan público, banquillos y técnicos. Márcalas como imágenes sin objetos válidos. Son importantes para reducir falsos positivos.

### Control de calidad

Antes de entrenar, revisa:

- clases intercambiadas;
- cajas duplicadas;
- jugadores sin caja;
- cajas demasiado grandes;
- árbitros etiquetados como jugadores;
- porteros etiquetados unas veces como `player` y otras como `goalkeeper`;
- balones dudosos.

Cuando tengas un primer modelo, usa Label Assist para acelerar el etiquetado, pero revisa manualmente sus propuestas.

## Fase 5: dividir el dataset sin contaminar la prueba

No repartas aleatoriamente frames contiguos del mismo vídeo entre entrenamiento y validación. El modelo podría ver escenas casi idénticas en ambos grupos y parecer mejor de lo que realmente es.

Divide por partido o sesión:

```text
70 % de los partidos → train
20 % de los partidos → valid
10 % de los partidos → test
```

Ejemplo:

- partidos 1–7: entrenamiento;
- partidos 8–9: validación;
- partido 10: prueba final.

El conjunto `test` debe contener al menos un partido que el modelo nunca haya visto.

## Fase 6: generar una versión en Roboflow

1. Abre **Versions**.
2. Crea una nueva Dataset Version.
3. Redimensiona conservando la relación de aspecto.
4. Evita recortes agresivos: pueden eliminar jugadores situados en los extremos.
5. Utiliza aumentos moderados de brillo, exposición, desenfoque y ruido.
6. No uses volteo vertical.
7. El volteo horizontal es válido para fútbol.
8. Exporta la versión en un formato YOLO/Ultralytics que incluya `data.yaml`.

Descomprime el dataset, por ejemplo, en:

```text
C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\dataset\futbol_club_v1
```

La estructura esperada será parecida a:

```text
futbol_club_v1\
├── data.yaml
├── train\
│   ├── images\
│   └── labels\
├── valid\
│   ├── images\
│   └── labels\
└── test\
    ├── images\
    └── labels\
```

Abre `data.yaml` y confirma que contiene las cinco clases correctas.

## Fase 7: entrenar con la RTX 3080

Activa el entorno del proyecto y comprueba CUDA:

```powershell
cd C:\Users\rober\Documents\Futbol
.\.venv\Scripts\Activate.ps1

python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Debe mostrar:

```text
True
NVIDIA GeForce RTX 3080
```

### Primer entrenamiento recomendado

Empieza con un modelo `s`, que permite comprobar rápidamente el dataset:

```powershell
yolo detect train `
  model=yolo11s.pt `
  data="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\dataset\futbol_club_v1\data.yaml" `
  epochs=100 `
  imgsz=1280 `
  batch=-1 `
  device=0 `
  workers=4 `
  patience=20 `
  project="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\runs" `
  name="club_v1_yolo11s"
```

Para una segunda versión con más precisión:

```powershell
yolo detect train `
  model=yolo11m.pt `
  data="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\dataset\futbol_club_v2\data.yaml" `
  epochs=150 `
  imgsz=1280 `
  batch=-1 `
  device=0 `
  workers=4 `
  patience=30 `
  project="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\runs" `
  name="club_v2_yolo11m"
```

Notas:

- `device=0` fuerza la primera GPU NVIDIA.
- `batch=-1` calcula automáticamente un lote adecuado.
- `imgsz=1280` ayuda con jugadores y balones pequeños, pero consume más VRAM.
- Si aparece un error de memoria, prueba `imgsz=960`, `batch=4` o `yolo11s.pt`.
- `patience` detiene el entrenamiento cuando deja de mejorar.

Los pesos importantes quedan en:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_vN_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_vN_yolo11n_last.pt
```

Usa `best.pt`, no `last.pt`.

### Primera versión entrenada en este proyecto

El ZIP recibido se ha descomprimido en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v1-primera-version
```

Se corrigió el nombre de clase `goolkeaper` a `goalkeeper` y se entrenó desde `BASE_yolo11n.pt`, 100 épocas, `imgsz=960`, `batch=8` y `device=0`. El modelo resultante está disponible en:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v1_yolo11n_best.pt
```

La prueba independiente tenía solo 3 imágenes: precisión 0,912, recall 0,327 y mAP50 0,421. El recall bajo confirma que hay que seguir incorporando frames variados antes de analizar partidos completos.

Para entrenar una nueva versión desde PowerShell:

```powershell
$env:ROBOFLOW_API_KEY = "TU_CLAVE_PRIVADA"
python -m scripts.train_model --data "C:\ruta\al\dataset_v2\data.yaml" --version v2 --device 0 --epochs 100 --imgsz 960 --batch 8
```

Antes de iniciar la GPU, el script comprueba que existen `.venv-roboflow`, la clave y los identificadores de Roboflow del `data.yaml`. Si la clave no está en la sesión, la pide con entrada oculta y no la almacena. Cuando termina, publica automáticamente `DATASET_vN_yolo11n_best.pt` como nuevo modelo para Label Assist y guarda el estado de la subida en `model_registry.json`. `--skip-roboflow-upload` queda reservado para una excepción explícita.

### Versiones y reentrenamiento incremental

El entrenamiento de una nueva versión no empieza desde cero por defecto. El script busca el `DATASET_vN_yolo11n_best.pt` más reciente y lo usa como punto de partida; esto es fine-tuning, no `resume=True`. Aun así, el `data.yaml` nuevo debe apuntar a un dataset combinado con las imágenes antiguas y las nuevas. Entrenar solo con las imágenes nuevas puede hacer que el modelo olvide situaciones anteriores.

La nomenclatura del catálogo central es:

```text
BASE_yolo11n.pt                  # referencia genérica de Ultralytics
DATASET_v1_yolo11n_best.pt       # mejor checkpoint de la versión v1
DATASET_v1_yolo11n_last.pt       # último checkpoint de la versión v1
DATASET_v2_yolo11n_best.pt       # mejor checkpoint de la versión v2
DATASET_v2_yolo11n_last.pt       # último checkpoint de la versión v2
```

El registro `model_registry.json` guarda dataset, versión, checkpoint, modelo de origen y parámetros principales. Solo la carpeta `club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights` alimenta el desplegable de la aplicación. Para reiniciar deliberadamente desde el modelo genérico, usa `--base-model "...\BASE_yolo11n.pt"`.

### Segunda versión entrenada en este proyecto

El ZIP `futbol-club-deteccion.v2-v2.yolov11.zip` se ha descomprimido en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v2-v2.yolov11
```

V2 contiene 55 imágenes: las 33 de V1 y 22 nuevas. El YAML traía la clase del portero escrita como `goolkeaper`; se corrigió a `goalkeeper` antes de entrenar para que el modelo siga siendo compatible con la aplicación.

Se entrenó `DATASET_v2_yolo11n_best.pt` desde `DATASET_v1_yolo11n_best.pt` mediante fine-tuning, en la RTX 3080 con CUDA (`device=0`), durante 100 épocas, `imgsz=960` y `batch=8`. Los pesos publicados son:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v2_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v2_yolo11n_last.pt
```

En la misma validación V2, V1 obtuvo mAP50 0,225 y V2 obtuvo mAP50 0,656. La muestra es pequeña, por lo que el modelo debe seguir validándose con vídeos reales del club.

### Tercera versión entrenada en este proyecto

El ZIP `futbol-club-deteccion.v3-v3.yolov11.zip` se ha descomprimido en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v3-v3.yolov11
```

V3 contiene 91 imágenes: las 55 de V2 y 36 nuevas. El YAML original incluía `goolkeaper` además de `goalkeeper`, por lo que se normalizó a las cinco clases del proyecto y se remapearon los índices de las etiquetas antes del entrenamiento. No había cajas duplicadas en las anotaciones (`IoU >= 0,98`: 0 pares); los dobles que aparezcan durante la inferencia son predicciones del modelo, no etiquetas duplicadas.

Se entrenó `DATASET_v3_yolo11n_best.pt` desde `DATASET_v2_yolo11n_best.pt` mediante fine-tuning, en la RTX 3080 con CUDA (`device=0`), durante 100 épocas, `imgsz=960` y `batch=8`.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v3_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v3_yolo11n_last.pt
```

En las mismas 18 imágenes de validación V3, V2 obtuvo mAP50 0,471 y V3 0,789. La muestra sigue siendo limitada: V3 puede utilizarse para proponer etiquetas, pero todas deben revisarse antes de aprobarlas.

### Cuarta versión entrenada en este proyecto

El ZIP `futbol-club-deteccion.v4-v4.yolov11.zip` se ha normalizado en:

```text
club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v4-v4.yolov11
```

V4 contiene 152 imágenes únicas: 91 ya estaban en V3 y 61 son nuevas. Tiene 3.684 cajas, no contiene imágenes duplicadas y no se encontraron cajas de la misma clase prácticamente idénticas (`IoU >= 0,95`). Las clases `goalkeeper` y `goolkeaper` se fusionaron en `goalkeeper`, por lo que el entrenamiento utiliza las cinco clases canónicas del proyecto.

Se entrenó `DATASET_v4_yolo11n_best.pt` desde `DATASET_v3_yolo11n_best.pt` mediante fine-tuning, en la RTX 3080 con CUDA (`device=0`), durante 100 épocas, `imgsz=960` y `batch=8`.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v4_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v4_yolo11n_last.pt
```

Comparados sobre las mismas 30 imágenes de validación V4:

| Modelo | Precisión | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| V3 | 0,730 | 0,650 | 0,682 | 0,295 |
| V4 | 0,856 | 0,689 | 0,748 | 0,324 |

V4 mejora las cuatro métricas. Su peso `best` se subió correctamente a Roboflow, proyecto `futbol-club-deteccion`, versión 4, para usarlo como nuevo modelo de Label Assist.

### Quinta versión entrenada en este proyecto

V5 contiene 250 imágenes únicas y 6.134 cajas: conserva las 152 imágenes de V4 e incorpora 98 imágenes de un vídeo nuevo. Roboflow distribuyó esas 98 imágenes entre entrenamiento (54), validación (31) y prueba (13). Las clases `goalkeeper` y `goolkeaper` se fusionaron otra vez antes del entrenamiento y no se detectaron imágenes ni cajas duplicadas.

Se entrenó `DATASET_v5_yolo11n_best.pt` desde `DATASET_v4_yolo11n_best.pt` mediante fine-tuning con CUDA en la RTX 3080. La parada temprana finalizó en la época 67 y eligió el checkpoint de la época 37.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v5_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v5_yolo11n_last.pt
```

Comparación sobre el dataset V5:

| Conjunto | Modelo | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| Validación (75 imágenes) | V4 | 0,793 | 0,545 | 0,598 | 0,258 |
| Validación (75 imágenes) | V5 | 0,794 | 0,588 | 0,638 | 0,263 |
| Prueba (50 imágenes) | V4 | 0,801 | 0,567 | 0,614 | 0,287 |
| Prueba (50 imágenes) | V5 | 0,787 | 0,556 | 0,623 | 0,273 |

El resultado es mixto: V5 mejora claramente en validación y ligeramente en mAP50 de prueba, especialmente en jugadores y porteros, pero pierde algo de recall y precisión de ajuste de las cajas en prueba. No debe interpretarse como una mejora absoluta en todas las situaciones. Además, solo 13 de las imágenes nuevas quedaron en `test` y todas proceden del mismo vídeo; hará falta otro vídeo independiente para una conclusión sólida.

### Sexta versión entrenada en este proyecto

V6 contiene 311 imágenes únicas y 7.666 cajas: las 250 imágenes de V5 más 61 nuevas. Se fusionó de nuevo `goolkeaper` con `goalkeeper` y no se detectaron imágenes ni cajas duplicadas.

Se entrenó desde `DATASET_v5_yolo11n_best.pt` con una configuración adaptada a 10 GB de VRAM: `imgsz=960`, `batch=4`, `workers=0`, `cache=False`, `device=0` y 100 épocas. El modelo utilizó aproximadamente 1,8 GB de VRAM durante la fase de entrenamiento; incluyendo Windows y otras aplicaciones, el máximo observado rondó 5,4 GB. Los 32 GB de RAM ayudan a preparar y suministrar imágenes, pero no sustituyen la VRAM de la GPU.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v6_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v6_yolo11n_last.pt
```

| Conjunto | Modelo | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| Validación (62 imágenes) | V5 | 0,806 | 0,603 | 0,649 | 0,268 |
| Validación (62 imágenes) | V6 | 0,758 | 0,658 | 0,659 | 0,273 |
| Prueba (47 imágenes) | V5 | 0,812 | 0,550 | 0,621 | 0,272 |
| Prueba (47 imágenes) | V6 | 0,750 | 0,629 | 0,656 | 0,269 |

V6 encuentra bastantes más objetos reales: en prueba, el recall de `player` sube de 0,610 a 0,708, el de `goalkeeper` de 0,703 a 0,823 y el de `referee` de 0,621 a 0,780. A cambio, la precisión global baja y pueden aparecer algunas cajas falsas adicionales. Para tracking y mapas tácticos suele ser preferible no perder jugadores; ajusta la confianza de la aplicación si los falsos positivos resultan excesivos. El balón sigue necesitando más ejemplos específicos.

### Séptima versión entrenada en este proyecto

V7 contiene 588 imágenes únicas y 14.810 cajas: las 311 imágenes de V6 más 277 nuevas. No hay imágenes ni cajas duplicadas y Roboflow ya utiliza las cinco clases correctas sin `goolkeaper`.

Se entrenó desde `DATASET_v6_yolo11n_best.pt` mediante fine-tuning con `imgsz=960`, `batch=16`, `workers=0`, `cache=False` y CUDA. El uso total observado rondó 6,2 GB de los 10 GB de la RTX 3080. La parada temprana finalizó en la época 95 y seleccionó la época 65.

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v7_yolo11n_best.pt
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v7_yolo11n_last.pt
```

| Conjunto | Modelo | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| Validación (59 imágenes) | V6 | 0,670 | 0,510 | 0,565 | 0,271 |
| Validación (59 imágenes) | V7 | 0,791 | 0,537 | 0,593 | 0,291 |
| Prueba (55 imágenes) | V6 | 0,895 | 0,554 | 0,592 | 0,310 |
| Prueba (55 imágenes) | V7 | 0,895 | 0,542 | 0,630 | 0,320 |

V7 mejora claramente la clase prioritaria `player`: en prueba, precisión de 0,836 a 0,873, recall de 0,647 a 0,675, mAP50 de 0,726 a 0,774 y mAP50-95 de 0,325 a 0,362. También mejoran `referee` y `assistant_referee`. La principal regresión es `goalkeeper`, cuyo recall de prueba baja de 0,770 a 0,590; conserva V6 para comparar porteros y prioriza ejemplos difíciles de portero en V8. El balón sigue sin una detección fiable.

### Cuándo crear la siguiente versión

Mientras el dataset tenga menos de unas 500 imágenes, reentrena cada 60–100 imágenes nuevas que estén revisadas y aporten situaciones distintas. El paso de 91 a 152 imágenes de V3 a V4 añadió 61 muestras —un crecimiento aproximado del 67 %—, por lo que estaba plenamente justificado.

No cuentes una imagen y su archivo `.txt` como dos archivos: juntos forman una muestra etiquetada. La diversidad es más importante que el número bruto. Adelanta una versión con 30–50 muestras si corrigen un fallo concreto importante, como detecciones dobles, jugadores muy lejanos, porteros o una cámara nueva. Cuando superes unas 500 imágenes, agrupa normalmente 100–200 nuevas por entrenamiento.

Cada dataset nuevo debe seguir siendo acumulativo: imágenes antiguas más nuevas. El script parte del `best` más reciente, pero conviene comparar periódicamente —por ejemplo, cada tres o cinco versiones— ese fine-tuning con un entrenamiento iniciado desde `BASE_yolo11n.pt`, usando siempre el mismo conjunto de prueba fijo.

## Fase 8: subida automática a Roboflow para Label Assist

La subida se ejecuta automáticamente al terminar `scripts.train_model`. La publicación del peso y el etiquetado asistido siguen siendo dos pasos distintos:

1. sube el peso entrenado a una versión concreta del proyecto;
2. abre **Annotate** y utiliza **Label Assist** para que Roboflow proponga las cajas;
3. revisa y corrige las propuestas antes de aprobarlas;
4. incorpora los casos difíciles corregidos al siguiente dataset.

Prepara una vez el entorno de subida:

```powershell
py -3.12 -m venv .venv-roboflow
.\.venv-roboflow\Scripts\python.exe -m pip install -r requirements-roboflow.txt
$env:ROBOFLOW_API_KEY = "TU_CLAVE_PRIVADA"
```

El entorno de subida es mínimo: el script no carga el pipeline de análisis y no necesita `pandas`, `supervision` ni OpenCV.

El script lee automáticamente del `data.yaml` el workspace, proyecto y versión. Para comprobar o reintentar manualmente el modelo más reciente:

```powershell
.\.venv-roboflow\Scripts\python.exe -m scripts.upload_model_to_roboflow --dry-run --allow-unsupported
```

Para ejecutar la subida manual de V7:

```powershell
.\.venv-roboflow\Scripts\python.exe -m scripts.upload_model_to_roboflow `
  --model ".\club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v7_yolo11n_best.pt" `
  --allow-unsupported
```

Los modelos V1, V2, V3, V4, V5, V6 y V7 fueron entrenados con Ultralytics 8.4.108. Roboflow documenta YOLO11 con `ultralytics<=8.3.40`; por eso la subida automática intenta estos pesos con `--allow-unsupported` y registra cualquier error. Para máxima compatibilidad, las siguientes versiones pueden entrenarse en un entorno Python 3.12 con `requirements-roboflow-training.txt`.

En **Annotate**, pulsa la varita de **Label Assist**, selecciona el modelo en **Your Models** y elige las clases. Label Assist añadirá las predicciones al abrir las imágenes; no sustituye la revisión humana.

## Fase 9: validar antes de integrarlo

Ejecuta la validación:

```powershell
yolo detect val `
  model="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v1_yolo11n_best.pt" `
  data="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\dataset\futbol-club-deteccion.v1-primera-version\data.yaml" `
  imgsz=1280 `
  device=0
```

Revisa por clase:

- precisión: cuántas detecciones son correctas;
- recall: cuántos objetos reales consigue encontrar;
- mAP50 y mAP50-95;
- matriz de confusión;
- imágenes de predicción guardadas por Ultralytics.

Para este proyecto, el recall de `player` es especialmente importante. Una precisión alta con recall bajo significa que el modelo se equivoca poco, pero deja muchos jugadores sin detectar.

Prueba también un partido completamente nuevo:

```powershell
yolo detect predict `
  model="C:\Users\rober\Documents\Futbol\club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights\DATASET_v1_yolo11n_best.pt" `
  source="D:\Partidos\partido_nunca_visto.mp4" `
  imgsz=1280 `
  conf=0.25 `
  device=0 `
  save=True
```

No evalúes únicamente números. Mira el vídeo resultante y comprueba:

- jugadores lejanos;
- cruces y oclusiones;
- portero;
- árbitro;
- banquillos y público;
- cambios de plano;
- sombras;
- balón, si lo incluiste.

## Fase 10: usar `best.pt` en Fútbol 2D

1. Ejecuta la aplicación:

```powershell
python -m streamlit run app.py
```

2. En **Modelo YOLO / Roboflow**, selecciona el modelo entrenado en el desplegable. La aplicación solo descubre los `.pt` de `club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights`. Para incorporar un modelo externo, cópialo allí con un nombre versionado y reinicia la aplicación.

3. Selecciona la categoría del vídeo en **Categoría del vídeo**.
4. Selecciona `auto` o `cuda`.
5. Analiza primero 30 segundos.
6. Revisa las cajas, equipos y tracks.
7. Si el resultado es correcto, procesa un partido más largo.

Cambiar de modelo modifica la clave de caché, por lo que el vídeo se volverá a procesar automáticamente.

## Fase 11: mejorar el modelo de forma iterativa

No intentes crear el dataset perfecto a la primera:

1. Entrena `v1`.
2. Ejecútalo sobre vídeos nuevos.
3. Guarda los frames donde falla.
4. Corrige falsos positivos y objetos no detectados.
5. Añade esos casos difíciles a Roboflow.
6. Crea `Dataset Version v2`.
7. Entrena de nuevo desde pesos preentrenados.
8. Compara siempre sobre el mismo conjunto de prueba.

Prioriza ejemplos donde:

- no detecta jugadores lejanos;
- confunde árbitro y portero;
- detecta público o banquillo;
- pierde jugadores al cruzarse;
- el balón es muy pequeño;
- cambia la iluminación;
- aparecen nuevas equipaciones.

El tracking no se entrena con estas cajas: ByteTrack utiliza las detecciones del modelo. Mejorar detecciones consistentes entre frames suele mejorar también el tracking, aunque las oclusiones largas pueden seguir necesitando fusión manual.

## Lista de comprobación

Antes de considerar listo un modelo:

- [ ] Las clases tienen nombres compatibles.
- [ ] Todos los jugadores válidos están etiquetados.
- [ ] Los partidos están separados entre train, valid y test.
- [ ] Hay fondos negativos con público y banquillos.
- [ ] Se ha probado un vídeo nunca visto.
- [ ] No hay más falsos positivos que con `BASE_yolo11n.pt`.
- [ ] Se detectan jugadores pequeños.
- [ ] Porteros y árbitros no se confunden constantemente.
- [ ] El modelo funciona en Fútbol 2D durante al menos 5 minutos.
- [ ] Se conserva el dataset y el `best.pt` de cada versión.
