# Estructura del proyecto

La carpeta raíz contiene únicamente el código, la documentación y las carpetas técnicas que la aplicación necesita para ejecutarse.

```text
Futbol\
├── app.py                         # interfaz Streamlit
├── football_analytics\            # detección, tracking, táctica y exportación
├── scripts\                       # entrenamiento, subida a Roboflow y pruebas
├── tests\                         # pruebas automáticas
├── club_data\                     # todos los datos del club y del entrenamiento
├── static\media\                  # copias compatibles con el reproductor web
├── outputs\                       # logs y salidas técnicas sin categoría
├── .analysis_cache\               # resultados reutilizables; carpeta oculta
├── .venv\                         # entorno de la aplicación; carpeta oculta
└── .venv-roboflow\                # entorno de subida a Roboflow; carpeta oculta
```

## Datos de cada equipo

Las cinco categorías fijas son `infantil`, `cadete`, `juvenil`, `aficionado` y `femenino`.

```text
club_data\equipos\<categoria>\
├── videos\       # vídeos subidos desde la interfaz
├── frames\       # frames seleccionados
├── datasets\     # datos propios de esa categoría
├── modelos\      # modelos específicos, si se crean
└── analisis\     # correcciones, calibraciones, CSV, JSON, PNG y MP4
```

Un vídeo elegido mediante ruta local no se copia. Sus resultados sí se guardan en `analisis` de la categoría seleccionada.

## Entrenamiento combinado

El detector recomendado se entrena con imágenes de todas las categorías. La categoría del club no es una clase de YOLO.

```text
club_data\entrenamiento\combinado\
├── dataset\
│   ├── archives\                  # ZIP originales V1, V2, V3...
│   └── futbol-club-deteccion.*\   # datasets descomprimidos y normalizados
├── runs\
│   ├── futbol_club_deteccion_v1_yolo11n\weights\
│   │   ├── BASE_yolo11n.pt
│   │   ├── DATASET_v1_yolo11n_best.pt
│   │   ├── DATASET_v2_yolo11n_best.pt
│   │   └── DATASET_v3_yolo11n_best.pt
│   └── _legacy_root_runs\         # comprobaciones antiguas archivadas
├── modelos\downloads\             # descargas originales conservadas
├── exports\
├── manifests\
└── frames\
```

El desplegable de la aplicación solo lee modelos válidos de la carpeta `weights`. El `DATASET_vN_*_best.pt` con la versión más alta se selecciona por defecto.

## Otras carpetas

- `club_data\logs\verification`: registros de comprobaciones anteriores.
- `.analysis_cache`: evita ejecutar otra vez el modelo con el mismo vídeo y configuración. Puede crecer; es normal que esté oculta.
- `static\media`: Streamlit necesita esta ruta para reproducir archivos grandes y formatos convertidos.
- `outputs`: se mantiene por compatibilidad con scripts y logs técnicos.
- `.git`, `.pytest_cache` y `__pycache__`: carpetas técnicas de Git y Python. No contienen vídeos ni datasets.

No muevas manualmente archivos de `static`, `.analysis_cache` o los entornos virtuales mientras la aplicación está abierta.
