# pamflow-sonopolis

Procesamiento de las grabaciones de monitoreo acústico pasivo del proyecto **Sonópolis**, recolectadas en Bogotá, Colombia. El proyecto busca promover el monitoreo de la biodiversidad por parte de la comunidad local, siguiendo el ciclo de monitoreo y protocolos establecidos de monitoreo acústico pasivo.

Código IAVH GDOC: **25-203**

## Relación con pamflow

Este repositorio es una copia de [pamflow](https://github.com/pamflow-org/pamflow) adaptada a Sonópolis. La documentación general del flujo de trabajo está en [pamflow.readthedocs.io](https://pamflow.readthedocs.io/en/latest/). Este README describe lo propio del proyecto; si difiere de la documentación general, para Sonópolis aplica lo que dice aquí.

| Componente propio o adaptado | Ubicación |
|---|---|
| Un entorno de configuración por periodo de muestreo y grupo taxonómico | `conf/sonopolis_*/` |
| Validación manual, umbrales de confianza por especie y observaciones validadas | pipeline `detection_validation` |
| Exportación de eventos al formato de la Colección de Sonidos Ambientales (CSA) | pipeline `export` |
| Clasificador personalizado para anuros | entorno `sonopolis_pb_anura` |
| Análisis del paisaje sonoro, patrones por área e integración de periodos | `notebooks/` |

## Dónde está cada cosa

| Recurso | Ubicación |
|---|---|
| Código | Este repositorio |
| Audio crudo y resultados más recientes | NAS FPVA (`TODO: ruta`) |
| Información del proyecto y metadatos | Repositorio [CEIBA - ma-sda_pam](https://i2d.humboldt.org.co/ceiba/resource?r=ma-sda_pam) |
| SiB Colombia Sonópolis | [Registros biológicos en SiB Colombia](https://biodiversidad.co/data?datasetKey=6007ea18-e37b-4557-8703-68d3cce38c65) |
| GBIF Sonópolis | [Registros biológicos en GBIF](https://www.gbif.org/dataset/6007ea18-e37b-4557-8703-68d3cce38c65) |
| Estado general del análisis | [Documento de Google](https://docs.google.com/document/d/1h1DNKkagv8bZr9yY7Y7_tkJQF01Mz1i0AjrgC-HXWNE/edit?usp=sharing) |
| Modelo personalizado de anuros | Zenodo, DOI [10.5281/zenodo.25762088](https://doi.org/10.5281/zenodo.25762088) |

## Periodos y entornos

Cada entorno define su hoja de campo, la carpeta de audio, los parámetros y la carpeta de salida. **Todos los comandos deben indicar el entorno con `--env`.**

| `--env` | Datos | Salida | Particularidad |
|---|---|---|---|
| `sonopolis_pa` | Periodo A | `data/output_pa` | Parámetros de detección de `conf/base` |
| `sonopolis_pb` | Periodo B, aves | `data/output_pb` | BirdNET sin filtro de ubicación, muestreo estratificado de segmentos |
| `sonopolis_pb_anura` | Periodo B, anuros | `data/output_pb_anura` | Clasificador personalizado `custom_model_v20261101` |

El clasificador incluye algunas especies de aves, pero **por ahora se ha usado solo para detectar anuros**. Se está evaluando si sus clases de aves mejoran el desempeño de BirdNET 2.4 (línea base).

## Instalación

Se requiere Python 3.11.

```bash
git clone https://github.com/juansulloa/pamflow-sonopolis.git
cd pamflow-sonopolis
conda create -n pamenv python=3.11
conda activate pamenv
pip install -r requirements-mac.txt   # en Windows: requirements-win.txt
```

## Datos de entrada

Estos archivos no están versionados: hay que copiarlos antes de correr el flujo.

| Entrada | Ubicación | Notas |
|---|---|---|
| Audio | `<audio_root_directory>/<deploymentID>/*.WAV` | Una carpeta por despliegue. El nombre de la carpeta debe coincidir con `deploymentID` en la hoja de campo. |
| Hoja de campo | `data/input/field_deployments/field_deployments_sheet_sonopolis_PA.xlsx` y `..._PB.xlsx` | Ver columnas abajo. |
| Especies objetivo | `data/input/target_species/target_species.csv` | Columna `scientificName`. |
| Modelo de anuros | `data/input/custom_model_v20261101/` | `Custom_Classifier.tflite` y `Custom_Classifier_Labels.txt`, descargados de [Zenodo](https://doi.org/10.5281/zenodo.25762088). |
| Plantilla CSA | `data/input/CSA_template/FMD_Eventos_pasivos_CSA.xlsx` | Libro en blanco, necesario para `export`. |

**Columnas de la hoja de campo.** Deben estar todas: `deploymentID`, `deploymentStartDate`, `deploymentStartTime`, `deploymentEndDate`, `deploymentEndTime`, `locationID`, `locationName`, `latitude`, `longitude`, `setupByName`, `setupByLastName`, `recorderID`, `recorderModel`, `recorderHeight`, `recorderConfiguration`, `coordinateUncertainty`, `deploymentGroups`, `habitat`, `deploymentComments`. No pueden tener vacíos `deploymentID`, las fechas y horas de inicio y fin, `latitude` y `longitude`. `deploymentID` no se puede repetir.

### Ajustar las rutas a su equipo

Antes de correr, revise en `conf/<entorno>/parameters.yml`:

- `audio_root_directory`: apunta al NAS o a un disco externo.
- `classifier_model_path` y `classifier_labels_path` (solo `sonopolis_pb_anura`): son rutas absolutas.

Un bloque definido en `conf/<entorno>/` (por ejemplo `species_detection_parameters`) reemplaza completo al de `conf/base/`, así que debe incluir todas sus claves.

## Flujo de trabajo

Los ejemplos usan `sonopolis_pb`; cambie el entorno según el periodo. Las rutas de salida son relativas a la carpeta de salida del entorno.

### 1. Procesamiento automático

```bash
kedro run --env=sonopolis_pb --pipeline=data_preparation
kedro run --env=sonopolis_pb --pipeline=quality_control
kedro run --env=sonopolis_pb --pipeline=species_detection
kedro run --env=sonopolis_pb --pipeline=acoustic_indices
kedro run --env=sonopolis_pb --pipeline=graphical_soundscape
```

| Pipeline | Qué produce | Carpeta |
|---|---|---|
| `data_preparation` | Tablas `media.csv` y `deployments.csv`. Es requisito de los demás. | `data_preparation/` |
| `quality_control` | Figuras de desempeño, ubicación y esfuerzo, audios atípicos y timelapses | `quality_control/` |
| `species_detection` | Detecciones, segmentos de audio por especie y formatos de anotación | `species_detection/` |
| `acoustic_indices` | Índices acústicos | `acoustic_indices/` |
| `graphical_soundscape` | Paisajes sonoros gráficos | `graphical_soundscape/` |

La primera vez conviene correrlos uno por uno y en este orden. `kedro run --env=<entorno>` sin `--pipeline` los corre todos, pero **no** incluye `detection_validation` ni `export`.

### 2. Validación manual

Se validan los segmentos generados por `species_detection` y se guardan uno o varios CSV en `<salida>/validation/validation_results/`, con una fila por segmento y estas columnas:

| Columna | Contenido |
|---|---|
| `fileName` | Ruta o nombre del segmento. El nombre debe comenzar con la probabilidad de clasificación (`0.464_...wav`). |
| `scientificNameProposed` | Especie propuesta por el modelo |
| `validationCategory` | `positive`, `negative`, `reassigned` o `uncertain` |
| `scientificNameValidated` | Especie correcta, cuando es `reassigned` |
| `classifiedBy` | Persona que validó |
| `favorite` | Segmento destacado |
| `validationComment` | Comentarios |

### 3. Umbrales y observaciones validadas

```bash
kedro run --env=sonopolis_pb --pipeline=detection_validation
```

Produce en `validation/` la tabla de segmentos validados, los umbrales de confianza por especie, las confusiones entre especies y `observations_thresholded.csv`. Los parámetros están en `conf/base/parameters/detection_validation.yml`.

### 4. Exportación

```bash
kedro run --env=sonopolis_pb --pipeline=export
```

Requiere `observations_thresholded.csv`. Produce en `export/`:

- `media_gbif.csv`, `deployments_gbif.csv` y `observations_gbif.csv`.
- `FMD_Eventos_pasivos_SONOPOLIS.xlsx`, en formato CSA. Los valores fijos (catalogador, localidades, periodos) están en `conf/base/parameters/export.yml`, y la fecha de catalogación (`csa_cataloged_date`) se define por entorno.

## Análisis complementarios

Son scripts independientes en `notebooks/`, que no se corren con `kedro run`. Varios tienen rutas escritas en el código: revíselas antes de ejecutarlos.

| Análisis | Script | Cómo correrlo |
|---|---|---|
| Etiquetado de sonidos con PANNs y composición del paisaje sonoro (biofonía, antropofonía, geofonía, silencio) | `notebooks/panns/01_*.py` a `03_*.py` | En un entorno conda aparte (`panns`), desde `notebooks/panns/`. Apuntan a `data/output_pb`. |
| Patrones de actividad diaria por área | `notebooks/acoustic_patterns_per_area/` | Ver su [README](notebooks/acoustic_patterns_per_area/README.md). |
| Mapa distrital del paisaje sonoro | `notebooks/mapa_paisaje_sonoro/soundscape_map.py` | Desde la raíz del repositorio; usa los resultados de PANNs. |
| Integración de periodos en un solo libro (I2D) | `notebooks/integrate_data_from_periods/integrate_periods.py` | Las fuentes se listan en `02_new_data/sources.csv`. |
| Paisajes sonoros gráficos con escala de color común | `notebooks/plot_graphical_soundscapes/plot_graphical_soundscapes.py` | Definir `GRAPHICAL_SOUNDSCAPES_DIR` y correr desde su carpeta. |

## Desarrollo

```bash
pytest               # pruebas
ruff check src/      # estilo
```

El código (identificadores, comentarios, docstrings y mensajes) se escribe en inglés.

## Licencia

Licencia MIT. Ver [LICENSE.md](LICENSE.md).
