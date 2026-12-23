# Reproducibilidad de los experimentos / Experiment Reproducibility

**ES:** Efecto Allee y umbrales de persistencia en autómatas celulares como modelos poblacionales

**EN:** The Allee Effect and Persistence Thresholds in Cellular Automata as Population Models

[Español](#español) · [English](#english)

## Español

### Uso de inteligencia artificial

Se utilizó Codex de OpenAI, con el modelo GPT-6 Astra, como asistente de
inteligencia artificial para apoyar la elaboración y organización del código,
la documentación y los procedimientos de reproducibilidad de este trabajo.

### Objetivo y contenido

Esta carpeta contiene el código para reconstruir las tres tablas y los tres
archivos gráficos utilizados en "Efecto Allee y umbrales de persistencia en autómatas celulares como modelos poblacionales". 
Los gráficos de Life son los dos paneles de una misma figura; `predictors.pdf` corresponde a la
segunda figura del documento.
Todos los datos intermedios se generan localmente al ejecutar los comandos.
El manuscrito no forma parte de este paquete.

Los comandos se ejecutan **desde esta carpeta**, que puede copiarse a un
repositorio independiente. 

### Instalación

Se necesita Python 3.10 o posterior. El barrido completo usa Linux, una GPU
NVIDIA, su controlador, CUDA Toolkit con `nvcc` y un compilador C++ compatible.
`pip` instala PyCUDA, pero no instala el controlador ni CUDA Toolkit.
El código usa `fcntl` para bloquear los directorios de simulación, por lo que
el flujo completo no está preparado para Windows nativo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
python -c "from ca_pycuda import gpu_info; print(gpu_info())"
```

Para análisis y pruebas en CPU, instalar solamente:

```bash
python -m pip install -r requirements.txt
```

Los análisis posteriores no requieren GPU, pero necesitan los datos que
produzca la etapa de simulación. El ejecutor del barrido no tiene un reemplazo
automático por CPU. LaTeX es opcional: solo hace falta para compilar las tablas,
no para generar los PDF de las figuras.

Entorno observado al preparar el paquete: Python 3.14, NumPy 2.5.3,
pandas 3.0.6, Matplotlib 3.11.2, SciPy 1.18.1, SymPy 1.14.0,
gmpy2 2.3.2 y PyCUDA 2026.1. Estas son versiones de referencia del entorno
inspeccionado; no constituyen una validación de todas las combinaciones de
versiones admitidas por los requisitos. Los metadatos históricos de simulación
identifican una NVIDIA GeForce GTX 1660 Ti with Max-Q Design.

### Ejecución completa y reanudación

Consultar primero el plan, sin producir resultados:

```bash
python reproduce.py all --dry-run
```

Ejecutar todas las etapas:

```bash
python reproduce.py all --workers 4
```

Reanudar después de una interrupción:

```bash
python reproduce.py all --workers 4 --resume
```

`--workers` controla los procesos del análisis polinómico, no las GPU.
`--resume` verifica y conserva archivos completos de reglas; una regla
interrumpida se vuelve a calcular. Las etapas posteriores reconstruyen sus
resultados; campo medio reutiliza su caché local de cálculos completados.
No ejecutar simultáneamente dos copias del flujo sobre esta misma carpeta.
Si se cambia el modelo o el algoritmo de campo medio, comenzar en otra copia
limpia para evitar reutilizar resultados incompatibles.

El diseño completo comprende **170.100.000 simulaciones**: 1.620 reglas,
7 tamaños, 3 radios, 50 densidades, 50 réplicas y 2 condiciones. Cada simulación
tiene 400 pasos. Es un trabajo intensivo; reservar espacio del orden de
100 GB para las salidas, con margen adicional según el sistema. No es una
demostración breve ni se proporciona un tiempo de ejecución garantizado.

### Etapas y archivos que intervienen

| Etapa | Comando | Scripts y resultados generados localmente |
|---|---|---|
| Simulación | `python reproduce.py simulate --resume` | `run_all_rules.py`, `ca_pycuda.py`, `ca_model.py`, `fragmentation.py`; genera cuatro barridos en `raw/`. |
| Preparación | `python reproduce.py prepare` | `prepare_data.py`, `summarize_positive_thresholds.py`, `prepare_model_inputs.py`; genera frecuencias, umbrales, catálogo de reglas y muestras de regresión. |
| Modelos estadísticos | `python reproduce.py models` | `plot_importance_all_radii.py`, `plot_threshold_univariate_bands.py`; calcula importancia LOOCV y pendientes. |
| Campo medio | `python reproduce.py mean-field --workers 4` | `compare_mean_field_ac.py`, `allee_sturm.py`; genera clasificaciones cruzadas y diferencias de umbrales. |
| Figuras finales | `python reproduce.py figures` | `plot_paper_life.py`, `plot_importance_combined.py`; escribe los tres PDF en `paper/figures/`. |
| Tablas finales | `python reproduce.py tables` | `export_paper_tables.py`; escribe las tres tablas LaTeX en `paper/tables/`. |

`reproduce.py all` ejecuta esas etapas en el orden indicado. Para construir
solamente los paneles de Life bastan `simulate`, `prepare` y
`python plot_paper_life.py`. Para importancia predictiva se necesita además
`models`. Las tablas de comparación requieren la etapa de campo medio.

### Correspondencia con el artículo

| Elemento del manuscrito | Construcción | Archivo final |
|---|---|---|
| `fig:vida`, panel por tamaño: radio 1, siete tamaños | Frecuencias de B3/S23 sin fragmentación → `plot_paper_life.py` | `paper/figures/life-size.pdf` |
| `fig:vida`, panel por radio: L=100, radios 1, 2, 3 | Frecuencias de B3/S23 y sus reglas normalizadas → `plot_paper_life.py` | `paper/figures/life-radius.pdf` |
| `fig:bandas`: importancia predictiva, inferior a la izquierda y superior a la derecha | `prepare_model_inputs.py` → `plot_importance_all_radii.py` → `plot_importance_combined.py` | `paper/figures/predictors.pdf` |
| `tab:pendientes`: modelo con min(a,c), sin fragmentación | `plot_threshold_univariate_bands.py` → `export_paper_tables.py` | `paper/tables/slopes.tex` |
| `tab:umbrales_rL`: campo medio frente a simulación | `compare_mean_field_ac.py` → `export_paper_tables.py` | `paper/tables/threshold-classification.tex` |
| `tab:diferencias_umbrales`: diferencias firmadas y absolutas | `compare_mean_field_ac.py` → `export_paper_tables.py` | `paper/tables/threshold-differences.tex` |

Los PDF finales tienen rótulos en inglés. Las tablas contienen entornos
`table` completos, con las etiquetas del manuscrito; deben reemplazar los
entornos originales, no insertarse dentro de ellos. No contienen valores
empíricos codificados manualmente. Las pendientes se redondean a dos decimales
y las diferencias a tres. Se conserva la disposición por categorías, radios
y tamaños; el exportador utiliza tablas sin los colores editoriales.
La representación gráfica conserva los datos y la organización de paneles;
no se promete identidad binaria con los PDF editados del manuscrito.

Para compilar una vista independiente de las tablas generadas:

```bash
cd paper
pdflatex tables.tex
cd ..
```

Para incorporar los resultados en el artículo, copiar los tres PDF a su
directorio `figures/` y sustituir cada tabla por el contenido del archivo `.tex`
correspondiente, o usar `\input{...}`. Se requiere `graphicx` para las tablas
anchas. Los scripts de ajustes también producen bandas y gráficos auxiliares
en `figuras/`; estos no son figuras adicionales del manuscrito.

### Diseño experimental que debe conservarse

- Reglas de referencia: B=[a,b] no vacío, con 1≤a≤b≤8; S=[c,d] no vacío,
  con 0≤c≤d≤8. Son 36×45=1.620 reglas. El orden lo define `load_rules`.
- Vecindad de Moore, radios r=1,2,3: z=8,24,48 vecinos. En r=1 se conserva
  exactamente la regla original. En r>1, `scale_rule_probability` minimiza
  por separado el error cuadrático integrado de activación para nacimiento
  y supervivencia entre intervalos enteros candidatos. Utiliza cuadratura
  de Gauss–Legendre; no basta multiplicar los límites por z/8.
- L=10,20,30,40,50,75,100; borde exterior fijo en cero; estados iniciales
  Bernoulli independientes; rho0=0.01,0.03,…,0.99; 50 réplicas por punto.
- Persistencia: densidad media de los últimos 50 pasos estrictamente mayor
  que 0.01, tras 400 pasos. No significa supervivencia a tiempo infinito.
- Condiciones: sin fragmentación y muro vertical central progresivo,
  situado entre columnas L//2−1 y L//2. Su altura es min(t,L), desde t=1;
  se eliminan enlaces que cruzan el interior del muro y se permite tocar
  su extremo. Con L impar, las dos partes difieren en una columna.

**El orden de semillas es parte del experimento.** El diseño histórico se
ejecutó primero para L=50,75,100 y luego para L=10,20,30,40, reiniciando la
semilla 12345 en cada barrido y en cada condición. El ejecutor reproduce:

| Carpeta | Orden de L | Fragmentación | Semilla |
|---|---|---|---|
| `raw/base_sin` | 50,75,100 | ninguna | 12345 |
| `raw/base_con` | 50,75,100 | vertical | 12345 |
| `raw/extension_sin` | 10,20,30,40 | ninguna | 12345 |
| `raw/extension_con` | 10,20,30,40 | vertical | 12345 |

Dentro de cada barrido se recorre regla → L → radio → densidad. Las dos
condiciones comparten semillas por lote. **No sustituir estos barridos por
uno con los siete tamaños:** cambia la asignación de semillas y puede cambiar
los conteos del artículo. `prepare_data.py` verifica semillas, réplicas,
parámetros, reglas efectivas y completitud antes de preparar los análisis.
No fusiona los CSV crudos en otra copia masiva.

### Definiciones de los análisis

La frecuencia empírica es el número de réplicas persistentes dividido por 50.
El umbral observado inferior/superior es la menor/mayor densidad ensayada
con alguna réplica persistente (**P empírica > 0**), sin interpolación.
Si no hay persistencia, ambos valores están ausentes. Los extremos pueden
encerrar huecos sin persistencia; se conserva el número de bloques positivos.

En la comparación principal, tocar 0.01 o 0.99 no cuenta como umbral interior
en ese lado. Las categorías son solo inferior, solo superior, ambos y ninguno.
«Ninguno» incluye tanto ausencia de persistencia como persistencia sin
transiciones interiores detectadas. Cada matriz para un L y r suma 1.620;
no se deben sumar tamaños distintos como si fueran reglas independientes.
También se calculan cruces interpolados de P=0.5 como referencia secundaria,
mediante `crossings` de `summarize_thresholds.py`; no alimentan las tablas
principales del artículo.

Campo medio usa el polinomio de `allee_sturm.py` y aislamiento de raíces con
Sturm. La salida principal conserva `todos_segun_codigo`: el extremo superior
de J se incluye aunque J no sea invariante y, en ese caso, es un candidato,
no un umbral de persistencia certificado. El algoritmo solo busca ese extremo
después de detectar el inferior; por ello la fila «solo superior» de campo
medio es cero y se omite en la tabla del artículo. También se genera la
selección `invariancia_verificada`. Los casos no resueltos se contabilizan;
el exportador no permite producir silenciosamente una tabla de 1.620 reglas
si se excluyeron casos.

Las diferencias son **simulación − campo medio**, calculadas por separado
para cada lado, usando únicamente reglas con ese umbral en ambos métodos.
La diferencia absoluta media se calcula antes de promediar, no como el
valor absoluto de la media firmada. Los archivos intermedios conservan el
número de pares utilizados.

Las regresiones usan los límites a,b,c,d de la **regla de referencia r=1**,
incluso cuando se analiza r=2 o r=3. La respuesta es log10 del umbral.
Para reproducir la selección histórica, se conservan reglas con el umbral
interior **en ambas condiciones de fragmentación**, por L y r; luego las
figuras de importancia y la tabla de pendientes usan solo la condición sin
fragmentación. Para el lado inferior se exige umbral>0.01 y para el superior
umbral<0.99, excluyendo valores ausentes. Esta selección es más específica
que analizar todas las reglas sin fragmentación.

La importancia compara OLS con intercepto y cuatro predictores
min(a,c), max(a,c), min(b,d), max(b,d). Arriba se muestra el aumento del RMSE
LOOCV al quitar una variable; abajo, el RMSE LOOCV de cada modelo univariado.
Las pendientes proceden de un ajuste nuevo con solo min(a,c) e intercepto,
no del coeficiente de ese predictor en el modelo multivariado.

### Pruebas y alcance de la verificación

Pruebas matemáticas y geométricas en CPU, sin generar CSV:

```bash
python -B -m unittest test_mean_field_ac.SturmTests test_fragmentation.Geometry test_fragmentation.GrowingTables
```

La suite completa de comparación crea CSV temporales durante las pruebas;
las pruebas GPU requieren un entorno CUDA funcional:

```bash
python -B -m unittest test_mean_field_ac test_fragmentation
```

Durante la preparación del paquete se verificó, leyendo los resultados
existentes del proyecto sin copiarlos, que las tres tablas exportadas
coinciden con todos los valores del manuscrito, que la muestra pareada de
regresión coincide con la original, que el escalado reproduce las 4.860
combinaciones regla/radio del catálogo y que las semillas de Life corresponden
a los cuatro barridos históricos. También se comprobó la sintaxis y el plan
de ejecución. No se volvió a ejecutar el barrido completo de 170 millones de
simulaciones ni una instalación limpia de CUDA al preparar este paquete.
Cambios de bibliotecas, hardware o redondeo pueden afectar casos próximos a
un umbral; conservar las versiones y los metadatos del entorno ejecutado.

Como análisis adicional del texto sobre fragmentación, después de `prepare`:

```bash
python analyze_fragmentation_threshold_effect.py
```

Esto genera estadísticas pareadas de aumentos, descensos e igualdad del umbral
inferior en `efecto_fragmentacion_umbral_izquierdo/`.

### Archivos auxiliares y publicación

`extend_experiments.py` contiene únicamente las funciones originales de lectura
y validación que necesita `--resume`; no es un segundo ejecutor.
`thirds_neighborhoods.py` se incluye por las dependencias del motor y sus pruebas;
el artículo utiliza un muro central, no el modo de dos muros.
`SOURCES.md` documenta la procedencia y las adaptaciones de los scripts.
`.gitignore` excluye resultados, cachés y entornos virtuales. Publicar el
contenido de esta carpeta como raíz del repositorio, conservando solo las
fuentes y la documentación incluidas. No se incluyen resultados precalculados.

## English

### Use of artificial intelligence

OpenAI Codex, using the GPT-6 Astra model, was used as an AI assistant to support
the development and organization of the code, documentation, and
reproducibility procedures for this work.

### Purpose and contents

This folder contains the code to reproduce the three tables and the three graphics files used in “The Allee Effect and Persistence Thresholds in Cellular Automata as Population Models.”

The Game of Life plots form the two panels of the first figure, while predictors.pdf corresponds to the second figure in the manuscript.

All intermediate data are generated locally when the commands are run.

The manuscript is not included in this package.

Run the commands **from this directory**. It can be copied into an independent
repository and does not require files from the original project.

### Installation

Use Python 3.10 or newer. Full simulations require Linux, an NVIDIA GPU,
its driver, CUDA Toolkit with `nvcc`, and a compatible C++ compiler.
Installing PyCUDA with pip does not install the driver or CUDA Toolkit.
The simulator uses `fcntl` directory locks, so the full workflow does not
support native Windows.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
python -c "from ca_pycuda import gpu_info; print(gpu_info())"
```

For CPU analysis and tests only:

```bash
python -m pip install -r requirements.txt
```

Downstream analysis runs on CPU but requires data generated by the simulation
stage. There is no automatic CPU fallback for the full sweep. LaTeX is optional
and is only needed to compile the tables, not to produce figure PDFs.

The environment inspected when preparing this package used Python 3.14,
NumPy 2.5.3, pandas 3.0.6, Matplotlib 3.11.2, SciPy 1.18.1, SymPy 1.14.0,
gmpy2 2.3.2, and PyCUDA 2026.1. These are reference versions, not a claim that
every version combination allowed by the requirements has been tested.
Historical simulation metadata identifies an NVIDIA GeForce GTX 1660 Ti
with Max-Q Design.

### Full execution and resuming

Preview the complete command sequence without generating results:

```bash
python reproduce.py all --dry-run
```

Execute all stages, or resume an interrupted run:

```bash
python reproduce.py all --workers 4
python reproduce.py all --workers 4 --resume
```

`--workers` controls polynomial analysis processes, not GPUs. `--resume`
validates and retains completed rule files; an interrupted rule is recomputed.
Downstream stages rebuild their results, while mean-field analysis reuses
its local completed-calculation cache. Do not run concurrent workflows in
the same directory. Use a fresh copy if changing the model or mean-field
algorithm to avoid incompatible cached results.

The full design contains **170,100,000 simulations**: 1,620 rules × 7 sizes ×
3 radii × 50 densities × 50 replicates × 2 conditions, with 400 steps each.
This is a substantial computational job. Plan for output storage on the order
of 100 GB, with additional margin depending on the system. No fixed runtime
is promised.

### Stages and dependencies

| Stage | Command | Scripts and locally generated outputs |
|---|---|---|
| Simulate | `python reproduce.py simulate --resume` | `run_all_rules.py`, `ca_pycuda.py`, `ca_model.py`, `fragmentation.py`; four sweeps under `raw/`. |
| Prepare | `python reproduce.py prepare` | `prepare_data.py`, `summarize_positive_thresholds.py`, `prepare_model_inputs.py`; frequencies, thresholds, rule catalog, regression samples. |
| Fit models | `python reproduce.py models` | `plot_importance_all_radii.py`, `plot_threshold_univariate_bands.py`; LOOCV importance and slopes. |
| Mean field | `python reproduce.py mean-field --workers 4` | `compare_mean_field_ac.py`, `allee_sturm.py`; classification matrices and threshold differences. |
| Final figures | `python reproduce.py figures` | `plot_paper_life.py`, `plot_importance_combined.py`; three PDFs under `paper/figures/`. |
| Final tables | `python reproduce.py tables` | `export_paper_tables.py`; three LaTeX tables under `paper/tables/`. |

`reproduce.py all` runs these stages in this order. Life panels alone require
`simulate`, `prepare`, then `python plot_paper_life.py`. Predictive importance
also requires `models`; comparison tables require mean-field analysis.

### Manuscript mapping

| Manuscript item | Construction | Final file |
|---|---|---|
| `fig:vida`, size panel: radius 1, seven sizes | Unfragmented B3/S23 frequencies → `plot_paper_life.py` | `paper/figures/life-size.pdf` |
| `fig:vida`, radius panel: L=100, radii 1,2,3 | B3/S23 and normalized-rule frequencies → `plot_paper_life.py` | `paper/figures/life-radius.pdf` |
| `fig:bandas`: lower/upper predictive importance, left/right columns | `prepare_model_inputs.py` → `plot_importance_all_radii.py` → `plot_importance_combined.py` | `paper/figures/predictors.pdf` |
| `tab:pendientes`: min(a,c)-only slopes, no fragmentation | `plot_threshold_univariate_bands.py` → `export_paper_tables.py` | `paper/tables/slopes.tex` |
| `tab:umbrales_rL`: mean field versus simulation | `compare_mean_field_ac.py` → `export_paper_tables.py` | `paper/tables/threshold-classification.tex` |
| `tab:diferencias_umbrales`: signed/absolute differences | `compare_mean_field_ac.py` → `export_paper_tables.py` | `paper/tables/threshold-differences.tex` |

Final figure labels are in English. Tables are complete `table` environments
with the manuscript labels: replace the original environments rather than
nesting them. No empirical table values are hard-coded. Slopes use two decimal
places and differences use three. Category/radius/size layout is retained,
with plain tables instead of editorial row colors. Figures retain the data
and panel organization; binary identity with the edited manuscript PDFs is
not promised.

Compile the generated standalone table preview using:

```bash
cd paper
pdflatex tables.tex
cd ..
```

Copy the three generated PDFs into the manuscript's `figures/` directory.
Replace each table with its corresponding `.tex` content or include it with
`\input{...}`. Wide tables require `graphicx`. Model-fitting scripts also
produce auxiliary bands and plots under `figuras/`; those are not additional
manuscript figures.

### Experimental design and random seeds

- Reference rules have nonempty B=[a,b], 1≤a≤b≤8, and nonempty S=[c,d],
  0≤c≤d≤8: 36×45=1,620 rules, ordered by `load_rules`.
- Moore neighborhoods with r=1,2,3 have z=8,24,48 neighbors. Radius 1 retains
  the original rule. For larger radii, `scale_rule_probability` separately
  minimizes integrated squared activation-probability error for birth and
  survival over candidate integer intervals using Gauss–Legendre quadrature.
  This is not simple multiplication of interval bounds by z/8.
- L=10,20,30,40,50,75,100; zero exterior boundary; independent Bernoulli
  initial states; rho0=0.01,0.03,…,0.99; 50 replicates per density.
- Persistence means mean density over the last 50 steps strictly above 0.01
  after 400 steps, not infinite-time survival.
- Conditions are no fragmentation and a growing central vertical barrier
  between columns L//2−1 and L//2. Its height is min(t,L), starting at t=1.
  Links crossing its interior are removed; tip contact is allowed. For odd L,
  the resulting parts differ by one column.

**Seed ordering is part of the experiment.** Historical simulations used
L=50,75,100 first and L=10,20,30,40 in a later extension, resetting seed 12345
for each sweep and each condition. The driver preserves these four runs:

| Directory | L order | Fragmentation | Seed |
|---|---|---|---|
| `raw/base_sin` | 50,75,100 | none | 12345 |
| `raw/base_con` | 50,75,100 | vertical | 12345 |
| `raw/extension_sin` | 10,20,30,40 | none | 12345 |
| `raw/extension_con` | 10,20,30,40 | vertical | 12345 |

Within each sweep the loop order is rule → L → radius → density. Conditions
share batch seeds. **Do not replace these runs with a single seven-size
sweep:** this changes seed assignment and can change manuscript counts.
`prepare_data.py` verifies seeds, replicate counts, parameters, effective
rules, and completeness, and aggregates without duplicating the full raw data.

### Analysis definitions

Empirical persistence frequency is persistent replicates divided by 50.
Observed lower/upper endpoints are the smallest/largest tested densities
with at least one persistent replicate (**empirical P > 0**), without
interpolation. Both endpoints are missing when no persistence is observed.
Endpoints may span gaps; the number of positive blocks is retained.

For the main comparison, an endpoint touching 0.01 or 0.99 does not count as
an interior threshold on that side. Categories are lower only, upper only,
both, and neither. Neither includes both no observed persistence and
persistence without detected interior transitions. Each radius/size matrix
must sum to 1,620; do not add sizes as independent sets of rules. Interpolated
P=0.5 crossings are also computed using `summarize_thresholds.crossings` as a
secondary reference, not as inputs to the manuscript's main tables.

Mean-field analysis uses the polynomial and Sturm root isolation from
`allee_sturm.py`. The main selection is `todos_segun_codigo`, which retains
the upper endpoint of J even when J is not invariant; it is then a candidate,
not a certified persistence threshold. The algorithm searches for this upper
endpoint only after finding a lower threshold. Consequently the mean-field
upper-only row is zero and omitted from the manuscript table. A separate
`invariancia_verificada` selection is also generated. Unresolved cases are
counted; the table exporter rejects totals smaller than 1,620 rather than
silently presenting incomplete results.

Differences are **simulation − mean field**, separately for each side and
only for rules where both methods detect that threshold. Mean absolute
difference averages absolute individual differences, not the absolute value
of the signed mean. Intermediate files retain paired sample sizes.

Regression predictors use a,b,c,d from the **radius-1 reference rule**, even
for r=2 or r=3. Responses are log10 thresholds. To reproduce the historical
sample, rules must have the relevant interior threshold **in both fragmentation
conditions**, within each L/r group; only the unfragmented condition is then
used for the importance figure and manuscript slope table. Lower endpoints
must exceed 0.01 and upper endpoints must be below 0.99; missing endpoints are
excluded. This is more restrictive than using all unfragmented rules.

Importance uses OLS with an intercept and four predictors: min(a,c), max(a,c),
min(b,d), max(b,d). The top panels show the increase in LOOCV RMSE on removing
a predictor; bottom panels show each single-predictor model's LOOCV RMSE.
Slopes come from a newly fitted intercept-plus-min(a,c) model, not from the
corresponding coefficient of the multivariate model.

### Tests and verification scope

CPU mathematical and geometry tests, without CSV generation:

```bash
python -B -m unittest test_mean_field_ac.SturmTests test_fragmentation.Geometry test_fragmentation.GrowingTables
```

The full comparison tests create temporary CSV files; GPU tests require CUDA:

```bash
python -B -m unittest test_mean_field_ac test_fragmentation
```

During package preparation, existing project results were inspected without
copying them. All exported table values matched the manuscript; the paired
regression sample matched the historical selection; normalization reproduced
all 4,860 rule/radius catalog entries; and Life seeds matched all four
historical sweeps. Source syntax and the execution plan were also checked.
The full 170-million-simulation experiment and a fresh CUDA installation were
not rerun during packaging. Library, hardware, and rounding changes can
affect cases close to thresholds; retain execution-environment versions and
generated metadata.

For the additional fragmentation analysis discussed in the text, after
`prepare`, run:

```bash
python analyze_fragmentation_threshold_effect.py
```

This writes paired lower-threshold increase/decrease/equality statistics to
`efecto_fragmentacion_umbral_izquierdo/`.

### Helper files and repository publication

`extend_experiments.py` contains only the original reading and validation
helpers needed by `--resume`; it is not another workflow runner.
`thirds_neighborhoods.py` is included for backend and test dependencies;
the paper uses one central barrier, not the two-barrier mode.
`SOURCES.md` records script provenance and adaptations. `.gitignore` excludes
results, caches, and virtual environments. Publish this directory's contents
as the repository root, retaining only the included sources and documentation.
No precomputed datasets are included.
