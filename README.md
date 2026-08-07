# Fútbol IA — análisis táctico 2D

Aplicación local para analizar vídeos horizontales de fútbol con un reproductor interactivo y un campo táctico 2D sincronizado. La interfaz está centrada únicamente en el análisis 2D: no existe una vista 3D ni se calculan posiciones tácticas automáticas para los jugadores de campo.

El detector responde a «dónde hay un jugador». El entrenador decide «quién es» y «qué función táctica tiene». Esas decisiones manuales se guardan por partido y siempre tienen prioridad.

## Funciones principales

- Procesamiento previo con YOLO, Supervision y ByteTrack; la reproducción nunca vuelve a ejecutar el modelo.
- Vídeo y campo 2D sincronizados, con reproducción, pausa, barra temporal, avance frame a frame y velocidades de `0,5×` a `4×`.
- Posición basada en el centro inferior de la caja, es decir, el contacto aproximado de los pies con el césped.
- Homografía manual o automática, dimensiones de campo configurables y estado visible de confianza.
- Filtrado de coordenadas imposibles, outliers, saltos bruscos y trayectorias inestables.
- Selección de jugadores desde el vídeo o el mapa 2D.
- Separación temporal de equipaciones con confianza, estado `Sin asignar` y calibración manual por partido.
- Nombre, dorsal, equipo, número y posición táctica asignados manualmente.
- Corrección y fusión de identidades de tracking por intervalo de frames.
- Línea defensiva manual de tres, cuatro o cinco jugadores, con orden definido por el entrenador.
- Métricas de la defensa en metros únicamente con calibración válida.
- Mapas de calor por jugador, grupo, equipo, parte, intervalo o posición táctica manual.
- Exportaciones CSV, JSON, PNG y MP4 anotado.
- Caché por vídeo y configuración para no repetir inferencia.

Los pesos entrenados y los datasets están fuera del control de versiones. Esta versión no reentrena, modifica ni sobrescribe ningún `.pt`.

## Instalación en Windows

Desde PowerShell:

```powershell
cd C:\Users\rober\Documents\Futbol
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Para una GPU NVIDIA compatible:

```powershell
python -m pip install --force-reinstall -r requirements-cuda.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

La aplicación muestra en la barra lateral si está usando CUDA o CPU.

## Ejecutar

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abre [http://localhost:8501](http://localhost:8501) si el navegador no se abre automáticamente.

## Analizar un vídeo nuevo

1. Selecciona la categoría del club.
2. Elige el modelo `DATASET_vN_yolo11n_best.pt` más reciente en el desplegable.
3. Configura confianza, muestreo y dispositivo.
4. Indica un color aproximado de la camiseta de cada equipo. El sistema aprende después los píxeles reales del vídeo; no compara cada caja únicamente con el color ideal.
5. Introduce las dimensiones del terreno; el valor inicial es `105 × 68 m`.
6. Indica hacia qué portería ataca cada equipo y si cambia de lado tras el descanso.
7. Carga el vídeo o pega una ruta local. La ruta local es recomendable para partidos de varios GB.
8. Prepara o carga una calibración.
9. Pulsa **Analizar vídeo**.

Cambiar controles dentro del formulario no ejecuta el modelo. Puedes preparar varios cambios y reanalizar una sola vez. Si vídeo, modelo y configuración coinciden con una ejecución anterior, se utiliza la caché.

### Controles de detección

- **Confianza mínima**: una cifra baja encuentra más jugadores lejanos, pero también acepta más falsos positivos. `0,25–0,35` suele ser un punto de partida útil.
- **Procesar 1 de cada N frames**: `1` procesa todos los frames; `2` procesa uno de cada dos. Un valor mayor es más rápido, pero reduce continuidad y precisión temporal.
- **Dispositivo**: `auto` usa CUDA si PyTorch la detecta; `cuda` la solicita expresamente; `cpu` fuerza el procesador.
- **Confianza mínima de equipación**: un valor mayor evita mezclas, pero deja más jugadores en gris como `Sin asignar`. Es preferible una duda visible a introducir un rival en el equipo equivocado.

El detector no utiliza clases `Defensa`, `Mediocentro` o `Delantero`. Las clases de Roboflow siguen siendo objetos como `player`, `goalkeeper`, `referee`, `assistant_referee` y `ball`.
Tampoco debes crear clases permanentes `equipo_1`, `equipo_2`, `verde` o `azul`: las equipaciones cambian en cada partido y esa separación se realiza después de detectar al jugador.

## Calibración y homografía

Sin una homografía fiable, el mapa sigue siendo útil como vista relativa, pero no muestra distancias como metros.

### Calibración manual recomendada

1. Activa **Abrir calibración manual guiada**.
2. Busca un frame con cuatro o más intersecciones o referencias conocidas de las líneas del terreno.
3. Para cada referencia introduce su píxel `(x_px, y_px)` y su coordenada real `(x_campo_m, y_campo_m)`.
4. Usa referencias repartidas por una zona amplia de la imagen; cuatro puntos muy juntos producen mala extrapolación.
5. Pulsa **Preparar esta calibración**.
6. Pulsa **Guardar calibración para este vídeo**.
7. Reanaliza para transformar todas las posiciones.

También se acepta JSON:

```json
{
  "image_points": [[230,170],[1690,170],[1870,900],[70,900]],
  "field_points": [[0,0],[105,0],[105,68],[0,68]]
}
```

La calidad combina error de reproyección y cobertura de los puntos. Una matriz de baja confianza no habilita distancias aunque matemáticamente pueda calcularse.

## Reproductor y mapa 2D

La pestaña **Vídeo + mapa 2D** contiene:

- reproducción, pausa, salto de frame y barra temporal;
- cajas y etiquetas activables;
- campo completo sin recortes;
- jugadores y balón sincronizados;
- dirección de ataque;
- línea defensiva manual;
- selección clicable en ambas vistas;
- distancia jugador-jugador, jugador-línea de fondo, jugador-lateral y jugador-punto manual;
- medición congelable mientras el vídeo continúa.

Las posiciones inválidas no se dibujan. Durante una oclusión corta puede mostrarse una estimación discontinua y de menor opacidad; al superar el límite configurado desaparece.

## Separar y corregir equipos

La pestaña **Equipos** es el paso recomendado inmediatamente después de analizar el vídeo:

1. Mueve **Instante para elegir muestras de camiseta** hasta un frame donde se vean bien ambos equipos.
2. Pulsa una caja para identificar al jugador o selecciónalo por su ID.
3. En **Muestras del equipo A** elige uno o varios jugadores de una equipación.
4. En **Muestras del equipo B** elige uno o varios de la otra equipación.
5. Pulsa **Recalibrar equipos sin ejecutar YOLO**.
6. Revisa el vídeo y el mapa. Si una identidad concreta sigue mal, selecciónala y pulsa **Asignar al equipo A/B**.

La recalibración utiliza las muestras de color ya guardadas durante el primer procesamiento: no vuelve a ejecutar el modelo y queda persistida para ese partido. Conviene elegir jugadores grandes, bien iluminados y sin oclusiones. Si es posible, usa dos o tres ejemplos por equipo tomados de zonas distintas del campo.

La clasificación combina el torso de la caja, varias observaciones temporales y la consistencia del tracking. Si un ID contiene colores de ambos equipos —por ejemplo, tras un cruce— se marca como `Sin asignar` en gris en vez de elegir un equipo sin seguridad. Los porteros se tratan aparte porque su equipación suele ser distinta.

## Editar posiciones tácticas

Abre **Editar posiciones tácticas**:

1. Elige un instante.
2. Pulsa un jugador en el frame o en el mapa 2D.
3. Asigna equipo y número táctico.
4. Elige una posición: portero, lateral, central, carrilero, mediocentro, interior, extremo, delantero o una posición personalizada.
5. Añade nombre y dorsal real si son conocidos.
6. Activa **Bloquear esta asignación**.
7. Guarda.

La asignación se aplica sobre los datos ya procesados; no vuelve a ejecutar YOLO. Un lateral seguirá siendo lateral aunque aparezca muy adelantado.

Para un intercambio o fragmentación de IDs, abre **Corregir o fusionar identidades de tracking**, elige el track de origen, la identidad correcta y, si corresponde, el intervalo de frames. La asociación también se aplica sin repetir inferencia.

## Línea defensiva

Abre **Línea defensiva**:

1. Elige Azul o Rojo.
2. Elige defensa de tres, cuatro o cinco.
3. Selecciona manualmente un jugador para cada posición del orden mostrado.
4. Configura cuántos frames puede estimarse una oclusión breve.
5. Configura el umbral de separación anormal.
6. Pulsa **Confirmar línea defensiva**.

Para cuatro jugadores, el orden es:

```text
Lateral derecho → Central derecho → Central izquierdo → Lateral izquierdo
```

La aplicación no sustituye ni reordena defensores por su ubicación momentánea. Con calibración válida calcula:

- distancia entre cada pareja adyacente;
- anchura total;
- altura media respecto a la portería propia;
- diferencia entre el defensor más adelantado y el más retrasado;
- desviación de cada jugador respecto al ajuste formado por sus compañeros;
- medias, mínimos, máximos y anomalías en un intervalo.

Todas se presentan como distancias estimadas.

## Mapas de calor

La pestaña **Mapas de calor** permite filtrar por:

- un jugador;
- varios jugadores;
- equipo completo;
- posición táctica asignada manualmente;
- primera parte, segunda parte, partido completo o intervalo.

Puedes configurar resolución, suavizado gaussiano, opacidad, confianza mínima, normalización por muestras o tiempo visible y orientación hacia la portería rival. Se excluyen duplicados por frame, outliers, posiciones inválidas e interpolaciones sin confianza suficiente.

La exportación crea:

```text
mapa_calor.png
mapa_calor_datos.csv
mapa_calor_matriz.csv
```

## Persistencia y salidas

Los cinco equipos iniciales son Infantil, Cadete, Juvenil, Aficionado y Femenino. Cada categoría usa:

```text
club_data\equipos\<categoria>\videos
club_data\equipos\<categoria>\analisis
```

Para cada partido se guardan:

- asignaciones de jugadores;
- nombres, dorsales y posiciones;
- correcciones de identidad;
- muestras de equipación y confianza mínima de equipos;
- integrantes y orden de la defensa;
- dimensiones del campo;
- orientación y descanso;
- calibración;
- configuración del mapa de calor.

La carpeta de análisis contiene, según las funciones utilizadas:

```text
posiciones.csv
resumen_jugadores.csv
mediciones_lineas.csv
mediciones.csv
analisis.json
mapa_calor.png
mapa_calor_datos.csv
mapa_calor_matriz.csv
<video>_anotado.mp4
calibracion_<id>.json
correcciones_<id>.json
```

El MP4 se genera en segundo plano, incluye cajas, etiquetas, el mini mapa opcional y solo las líneas defensivas confirmadas manualmente. No es interactivo.

## Arquitectura

```text
vídeo
  → pipeline.py: detección YOLO
  → Supervision ByteTrack
  → team_classifier.py: equipaciones, confianza y muestras del entrenador
  → geometry.py: calibración y homografía
  → assignments.py: IDs visuales y máximo 11 por equipo
  → trajectory.py: validación, outliers y suavizado
  → corrections.py: decisiones manuales e identidades
  → defensive_line.py: línea y métricas
  → heatmaps.py: densidad y exportación
  → interactive_video.py / app.py: representación 2D
```

Responsabilidades principales:

```text
app.py                                  Interfaz Streamlit
football_analytics/pipeline.py          Detección, tracking y preprocesado
football_analytics/team_classifier.py   Clasificación temporal de equipaciones
football_analytics/geometry.py          Calibración, homografía y confianza
football_analytics/trajectory.py        Validación y estabilización temporal
football_analytics/assignments.py       Límite de plantilla y números únicos
football_analytics/corrections.py       Asignaciones e identidades persistentes
football_analytics/defensive_line.py    Selección y métricas de la defensa
football_analytics/heatmaps.py          Mapas de calor validados
football_analytics/measurements.py      Distancias geométricas
football_analytics/interactive_video.py Reproductor Canvas sincronizado
football_analytics/video_overlay.py     MP4 anotado
football_analytics/storage.py           Caché y exportaciones
```

Los cálculos tácticos no están mezclados con el dibujo. Los antiguos componentes duplicados de visualización y la inferencia automática de líneas se eliminaron.

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Resultado actual:

```text
45 passed
```

Las pruebas cubren homografía, límites del campo, contacto de los pies, filtrado de outliers, suavizado, distancias, números únicos, clasificación temporal de equipaciones, ambigüedad tras cambios de identidad, muestras manuales de equipo, prioridad manual, portero con número 1, defensas de tres/cuatro/cinco, oclusión temporal, correcciones de identidad, persistencia, orientación entre partes, mapas de calor y hashes de los pesos locales.

## Pesos y entrenamiento

El selector lee exclusivamente:

```text
club_data\entrenamiento\combinado\runs\futbol_club_deteccion_v1_yolo11n\weights
```

Esta tarea no entrena modelos. Para el flujo de datasets y Roboflow consulta [GUIA_ENTRENAMIENTO_MODELO.md](GUIA_ENTRENAMIENTO_MODELO.md). El manifiesto [tests/model_weight_hashes.json](tests/model_weight_hashes.json) permite comprobar que los pesos locales permanecen idénticos byte a byte.

## Limitaciones conocidas

- Hasta disponer de partidos reales del club no puede validarse la robustez con esas cámaras, alturas, campos y equipaciones concretas.
- Una sola cámara no puede recuperar metros fiables si no se ven suficientes referencias del terreno.
- ByteTrack puede cambiar IDs tras una oclusión larga o un corte; por eso existe la corrección manual por intervalo.
- La separación automática puede quedar ambigua con petos casi idénticos, cajas muy pequeñas, contraluces u oclusiones. En esos casos la pestaña **Equipos** permite calibrar y bloquear la decisión sin reanalizar el vídeo.
- Los jugadores fuera de plano no tienen posición: no se inventan para completar once.
- El balón solo se representa cuando existe una detección válida.
- Velocidades, recorridos y distancias siguen siendo estimaciones condicionadas por calibración, tracking y frecuencia de muestreo.
