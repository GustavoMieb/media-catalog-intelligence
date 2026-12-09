# Media Catalog Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![rapidfuzz](https://img.shields.io/badge/rapidfuzz-record%20linkage-6250d6)](https://github.com/maxbachmann/RapidFuzz)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)

**Pipeline reproducible de calidad de datos e integración de dos fuentes cinematográficas
(TMDB + IMDb) sin identificador común, bajo el marco TDQM (Total Data Quality Management).**

El objetivo no es "juntar dos CSV": es **integrarlos de forma defendible y auditable**, produciendo
un catálogo maestro (`movie_master`) donde cada dato conserva la trazabilidad de qué fuente lo aportó,
tiene un score de calidad y queda marcado cuando las fuentes se contradicen.

**🇲🇽 Español (esta página) · [🇬🇧 English version](README.en.md) · [📄 Reporte técnico completo (47 pp.)](docs/Reporte_Final.pdf)**

---

## Resultados de un vistazo

| | |
|---|---|
| **970 862** registros de entrada (946 460 TMDB + 24 402 IMDb) | **19 862** fusiones fuertes · `linkage_score` medio **99.6** |
| **83 %** de IMDb reconstruido **sin identificador común** | **971** casos aislados para revisión humana (probable + manual) |
| **Sin imputar** budget/revenue · outliers marcados, no borrados | Trazabilidad y *Data Quality Score* **a nivel de campo** |
| Modelos **sin fuga** (5-fold CV): rentabilidad **ROC-AUC 0.93**, *revenue* **R² 0.93** | **5** problemáticas de negocio resueltas · marco **TDQM** |

---

## El problema

Las plataformas de *streaming*, distribuidoras y estudios toman decisiones financieras y de
mercadotecnia sobre metadatos que viven repartidos en fuentes distintas. Esas fuentes:

- usan **identificadores propios** que no son comparables (`tmdb_id` numérico vs. rutas `/title/tt…/`),
- nombran los campos distinto (`Generes`, `Plot Kyeword`) y con **errores de captura**,
- guardan el mismo atributo con **formatos heterogéneos** (`"2 hours 27 minutes"`, `"142"`, `"not-released"`),
- arrastran problemas sistemáticos: el **90 % de los años de IMDb** están almacenados con signo negativo;
  el campo `Run Time` de IMDb viene contaminado con presupuestos y *ratings*.

Un `merge` de pandas no resuelve nada de esto.

---

## El pipeline

```mermaid
flowchart TD
    A["TMDB · 946k registros"] --> P
    B["IMDb · 24k registros"] --> P
    P["1 · Perfilado<br/>diagnóstico de calidad por fuente"] --> C
    C["2 · Limpieza intra-fuente<br/>texto · fecha · duración · dinero · géneros"] --> F
    F["3 · Record linkage + Golden Record<br/>matching en cascada · linkage_score"] --> Q
    Q["4 · Outliers + auditoría<br/>IQR · Isolation Forest · flags"] --> R
    R["5 · Análisis<br/>modelos · recomendador · rankings"]
    F --> M[("movie_master.csv<br/>catálogo maestro trazable")]
    R --> O["40+ CSV · 30+ figuras"]
```

| Paso | Módulo | Salida |
|------|--------|--------|
| 1. **Perfilado** inicial y diagnóstico por fuente | `perfilado.py` | reporte de calidad por columna, diagnósticos específicos |
| 2. **Limpieza** intra-fuente por tipo de campo (texto, fecha, duración, dinero, conteos, géneros) | `limpieza.py` | `tmdb_clean.csv`, `imdb_clean.csv` |
| 3. **Record linkage** probabilístico + **Golden Record** | `fusion.py` | `movie_master.csv`, archivos de auditoría de *matches* |
| 4. **Perfilado posterior + outliers + auditoría** | `analisis_calidad.py` | `movie_master.csv` con flags, `audit_checks.csv` |
| 5. **Análisis**: consultas, modelos, recomendador, rankings y conclusiones | `analisis.py` + `consultas_*.py` | 40+ CSV y 30+ figuras |

### Record linkage en cascada

El corazón del proyecto: reconstruir qué película de IMDb corresponde a cuál de TMDB **sin un
identificador común**, de forma trazable y conservadora.

```mermaid
flowchart TD
    S["Pares candidatos<br/>bloqueados por (inicial, año)"] --> E1{"Match exacto<br/>título norm. + año"}
    E1 -->|sí| G["linkage_score compuesto<br/>título 60% · año 25% · duración 10% · género 5%"]
    E1 -->|no| E2{"Título exacto<br/>tolerancia año ±1"}
    E2 -->|sí| G
    E2 -->|no| E3{"Fuzzy matching<br/>rapidfuzz · token_set_ratio"}
    E3 -->|sí| G
    E3 -->|no| X["sin match"]
    G --> D{"score ≥ 90?"}
    D -->|strong_match| FU["Fusión 1-a-1 greedy"]
    D -->|probable / manual_review| EV["Persistir como evidencia<br/>NO se fusiona"]
```

El bloqueo por `(primera letra, año)` acota la comparación de **~946 k × 24 k** a algo tratable. El
`linkage_score` se renormaliza según las señales disponibles y se resuelve **greedy 1-a-1**.

### Decisiones de diseño

- **Nunca se imputan `budget` ni `revenue`.** Un valor imputado contaminaría los modelos y los
  rankings. Regla: *exactitud operativa > completitud cosmética.*
- **El cero financiero se interpreta como faltante** (`zero_as_missing`): $0 de presupuesto no
  significa que la película fuera gratuita, significa que el dato no se reportó.
- **Los outliers no se eliminan**, se marcan con flags (IQR univariado + Isolation Forest multivariado).
- **Trazabilidad a nivel de campo** (`source_trace`, `source_count`) y **conflict flags** cuando
  TMDB e IMDb no coinciden en duración, *rating*, año o género.
- **Data Quality Score por registro**: media ponderada de completitud, validez, consistencia,
  unicidad y trazabilidad.
- **Modelos sin fuga temporal**: los predictores se restringen a información previa al estreno; se
  descartan `popularity` y `vote_count` por ser posteriores al estreno (casi proxies del target),
  que inflarían las métricas sin servir para una decisión de inversión real.

---

## Resultados

- **946 460** registros TMDB + **24 402** IMDb → catálogo maestro unificado.
- **19 862** fusiones fuertes (`strong_match`); `linkage_score` medio **99.6**.
- Tasa de fusión sobre IMDb: **83 %**, reconstruida por similitud sin identificador común.
- `733` *probable* + `238` *manual review* aislados para revisión humana.
- Modelos predictivos **sin fuga temporal**, entrenados **solo con variables previas al estreno**
  (presupuesto, duración, año) y evaluados con **validación cruzada de 5 folds**:
  - Rentabilidad — RandomForest: **ROC-AUC 0.925 ± 0.001** (exactitud 0.860; línea base 0.500;
    regresión logística 0.589, señal no lineal).
  - *Revenue* (log1p) — RandomForest: **R² 0.931 ± 0.003** (Ridge 0.811; línea base 0.000).

  El presupuesto es el predictor dominante. Incluir popularidad y número de votos (señales
  posteriores al estreno) solo subía las cifras ~0.06 ROC-AUC / ~0.03 R²: se excluyen por fuga de datos.
  Cifras reproducibles por el pipeline en `outputs/model_*_results.csv`.
- Recomendador de contenido: TF-IDF (géneros + *keywords* + *overview*) + NearestNeighbors coseno.
- **5 problemáticas de negocio resueltas**: predicción de rentabilidad, estimación de *revenue*,
  recomendación, ranking estratégico de géneros para inversión y priorización de mercadotecnia.

---

## Stack

Python 3.11 · pandas · NumPy · scikit-learn · rapidfuzz · matplotlib

---

## Cómo ejecutar

```bash
pip install -r requirements.txt
python main.py                # pipeline completo
python main.py --step 1-3     # solo perfilado → fusión
python main.py --from 4       # desde outliers/auditoría (asume pasos previos hechos)
```

Los CSV fuente **no se incluyen** (`movies.csv` supera el límite de 100 MB de GitHub). Descárgalos
y colócalos en `data/`; el pipeline los detecta por nombre:

| Fuente | Nombres aceptados |
|--------|-------------------|
| TMDB | `movies.csv` · `tmdb_movies.csv` · `movies_metadata_cleaned_1900_2025.csv` |
| IMDb | `25k IMDb movie Dataset.csv` · `25k_imdb_movie_dataset.csv` · `imdb_movies.csv` |

Los resultados se escriben en `outputs/` (CSV) y `figures/` (PNG), que se crean automáticamente.

---

## Estructura

```
├── main.py                   # punto de entrada único
├── config.py                 # rutas, umbrales y constantes
├── utils.py                  # helpers de I/O, normalización y gráficas
├── perfilado.py              # paso 1
├── limpieza.py               # paso 2
├── fusion.py                 # paso 3 — record linkage + Golden Record
├── analisis_calidad.py       # paso 4 — outliers + auditoría
├── analisis.py               # paso 5 — modelos, recomendador, conclusiones
├── consultas_tmdb.py         # 5 consultas exclusivas TMDB
├── consultas_imdb.py         # 5 consultas exclusivas IMDb
├── consultas_multifuente.py  # 10 consultas integradas
└── docs/Reporte_Final.pdf    # reporte técnico completo
```

---

## Autoría

Proyecto final — *Calidad y Preprocesamiento de Datos*, Ciencia de Datos, UNAM (IIMAS).
Equipo: Ashley Yael López Espinoza · Denzel Gael Cruz Prieto · Gustavo Mier Basilio ·
Pedro Manuel Cardón Carrillo · Salma Annette Rodríguez Muñoz.

Código bajo licencia [MIT](LICENSE).
