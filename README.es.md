# rag-hibrido-pgvector — RAG híbrido sobre Postgres con seguridad por fila (RLS)

El asistente con permisos de [`rag-gobernado`](https://github.com/crisvd/rag-gobernado), reconstruido sobre un stack real: **Postgres + pgvector**, **recuperación híbrida** (texto completo + embeddings fusionados con RRF), un servicio **FastAPI** y **control de acceso aplicado por la propia base de datos** (Row-Level Security). Evaluado con honestidad: conjuntos separados de calibración, prueba y generalización, un "trinquete" de calidad en CI y las partes que **todavía no funcionan** escritas a la vista.

## Qué cambió respecto de `rag-gobernado`
- **Permisos:** antes los filtraba código Python; ahora **Postgres (RLS)**: incluso una consulta sin `WHERE` devuelve solo lo permitido. Tres roles de base de datos con mínimo privilegio, ninguno puede saltarse la RLS.
- **Búsqueda:** texto completo en español (sin tildes) **+ embeddings multilingües (pgvector, HNSW) + RRF**. Entiende sinónimos ("¿Me pagan la bencina si uso mi auto?" encuentra la política de kilometraje).
- **API:** FastAPI con identidad por llave en el servidor (el cliente nunca declara su rol), límite de tasa y validación.
- **Evaluación:** la compuerta tiene dos capas: *seguridad* (0 fugas, 100% de rechazos correctos) como compuerta dura, y *calidad semántica* como indicador con trinquete (puede mejorar, no empeorar).

## Resultados medidos (hybrid es el modo por defecto)
| Modo | Preguntas exactas | Sinónimos | Rechazos correctos | Fugas | Negativos difíciles rechazados |
|------|------------------:|----------:|-------------------:|------:|-------------------------------:|
| léxico | 100% | **0%** | 100% | 0 | 100% |
| vector | 86% | 58% | 100% | 0 | 0% |
| **híbrido** | **100%** | **58%** | **100%** | **0** | **0%** |

(En "negativos difíciles" este set tiene un solo caso: 0% o 100% es una única respuesta.)

En recuperación (recall@3) el léxico logra 42-50% en preguntas con sinónimos; el híbrido, 67-100%. **La seguridad es 0 fugas en todos los modos**, porque no depende del modelo.

**Lo que NO se logró, dicho claramente:** la exactitud en sinónimos (58-75%) está **bajo la meta de 90%** que fijé; el modelo pequeño puntúa varios sinónimos válidos en 0,39–0,43 y un umbral tan bajo también respondería preguntas ajenas. Y la búsqueda semántica pierde la protección natural del léxico frente a preguntas "cercanas pero sin respuesta". Ambos puntos están registrados y medidos, no escondidos.

## Hallazgos de ingeniería
1. El ruido del canal léxico dañaba la fusión (el híbrido rendía menos que el vector solo): se filtró por evidencia y el recall en sinónimos subió de 83% a 100%.
2. El "margen" debe medirse contra **otro documento**, no otro fragmento del mismo documento.
3. Un umbral único de coseno no separa los casos; con un modelo de costos explícito la compuerta calibrada mantiene 22/26 respuestas con 0 falsos claros (el mejor umbral único: 21/26 con 2 falsos difíciles): una mejora modesta, reportada como tal.
4. **RLS + HNSW puede dejar sin resultados a un rol restringido:** con 10.000 filas y un rol que ve el 3%, un plan HNSW forzado devolvió **0,8 de 10 filas (8% de recall)**; el escaneo iterativo lo corrige (83–86%) y el arranque exige pgvector ≥ 0.8.

## Cómo probarlo
```bash
git clone https://github.com/crisvd/rag-hibrido-pgvector && cd rag-hibrido-pgvector
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
docker compose up -d                       # Postgres 16 + pgvector (esquema, roles y RLS)
# el esquema solo se aplica a un volumen vacío: si cambió, primero `docker compose down -v` y luego ingest de nuevo
python -m ragh ingest                      # descarga el modelo (~220 MB) la primera vez
python -m ragh ask "¿Cuánto gana como máximo un gerente?" --role employee   # rechazado
python -m ragh ask "¿Cuánto gana como máximo un gerente?" --role hr         # respondido
python -m pytest                           # 150 tests contra un Postgres real
python -m pytest -m semantic               # 9 tests con el modelo real
```

**Como contenedor:** `docker build -t rag-hibrido-pgvector .` (~520 MB, sin secretos ni modelo dentro) y
`RAGH_API_KEYS='{"una-clave-larga": {"user": "ana", "roles": ["employee"]}}' docker compose --profile api up -d --build`.
El servidor escucha en **127.0.0.1 por defecto** (`RAGH_HOST`, `RAGH_PORT` o `serve --host/--port`). La imagen fija `RAGH_HOST=0.0.0.0`
porque un puerto publicado no llega a un proceso que solo escucha en el loopback del contenedor; eso solo es seguro porque el puerto se
publica en `127.0.0.1` (el compose lo hace) o queda en una red privada. Con `-p 8000:8000` en un servidor expuesto, las claves serían la
única barrera. Las claves de demostración se rechazan en cualquier host que no sea loopback. Corre como usuario no root. El modelo se
descarga en el primer `/ask` (volumen `/models`); `/health` no lo necesita. Con la base de datos caída, `/health` espera hasta 30 s
(el valor por defecto del pool) antes de fallar, así que el chequeo de la imagen la marca `unhealthy` y no devuelve un 503 rápido.

## Limitaciones
Corpus pequeño y sintético (12 documentos, 32 fragmentos); la compuerta se calibró con 53 consultas (riesgo de sobreajuste) y los sets de generalización son pequeños (cada pregunta mueve 6–8 puntos); generador extractivo (sin LLM); identidad de demostración; límite de tasa en memoria; sin metadatos de vigencia de documentos.

Docs: [PRD](docs/PRD.md) · [Arquitectura](docs/architecture.md) · [Decisiones y metodología](docs/DECISIONS.md) · [Escala](docs/SCALE.md) · [Configuración](docs/CONFIGURATION.md) · [Preguntas de empresas](docs/enterprise-qa.md) · [Costos](docs/finops-costs.md) · [Riesgos](docs/risk-matrix.md) · [Uso de IA](AI-USAGE.md)


**Re-ranking (opcional, apagado por defecto):** se probó un cross-encoder multilingüe sobre los 10 mejores fragmentos. Mejora la posición del documento correcto (recall@1 0,75 → 1,00 en el set reservado) pero **no cambia las respuestas**, porque los casos que fallan los rechaza el umbral de confianza y no un error de orden. Cuesta unos 95 ms por fragmento candidato. Detalle y límites en [docs/RERANKING.md](docs/RERANKING.md).
