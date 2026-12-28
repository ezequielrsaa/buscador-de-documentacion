# semantic-doc-search

Aplicación local para buscar por significado en documentación Markdown. Usa Sentence Transformers y no incluye LLM generativo ni chatbot.

## Alcance

- Ingesta determinista de archivos `.md`.
- Fragmentación conservadora con encabezados y rutas relativas.
- Embeddings normalizados persistidos en NumPy.
- Caché incremental por contenido y configuración.
- CLI, API local y baseline TF-IDF.

## Requisitos

- Python 3.11 o superior.
- Al menos 8 GB de RAM recomendados.
- Sin GPU requerida.

El modelo inicial es `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Su primera descarga requiere internet. Puede usar el modelo alojado por Hugging Face según su licencia y política; revisa la tarjeta del modelo antes de redistribuirlo. La licencia del código MIT no reemplaza la licencia del modelo.

## Instalación

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows CMD:

```bat
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

En Windows también puedes usar `.venv\Scripts\python.exe` explícitamente si prefieres no activar el entorno.

## Uso

```bash
docsearch index ./examples/docs --index-dir ./.docsearch
docsearch search "cómo configurar el proyecto" --index-dir ./.docsearch --top-k 5
docsearch search "entorno virtual" --index-dir ./.docsearch --json
docsearch evaluate ./evaluation/queries.jsonl --index-dir ./.docsearch
docsearch serve --index-dir ./.docsearch --host 127.0.0.1 --port 8000
```

Ejemplo real de búsqueda, ejecutado con el corpus incluido:

```text
Consulta: "como configurar el proyecto"
1. introduccion.md#127718028defa53d | introduccion.md | Introduccion | score=0.735024
   Esta documentación explica cómo configurar el proyecto localmente.
2. introduccion.md#8ba616c9aa3db426 | introduccion.md | Introduccion > Entorno virtual | score=0.477713
   Desde la raíz del proyecto crea un entorno con `python -m venv .venv`.
```

La puntuación es una similitud vectorial, no una probabilidad ni porcentaje de confianza.

## Configuración

El modelo, el tamaño de fragmento, el solapamiento, el máximo efectivo de tokens y el batch pueden cambiarse con opciones o mediante `IndexConfig`. Cada configuración incompatible invalida la reutilización del índice correspondiente.

## API

La API expone `GET /health` y `POST /search`. Es una demo local y no está preparada para exposición pública. Se recomienda ejecutar un solo worker para evitar duplicar el modelo en memoria.

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"entorno virtual","top_k":5}'
```

## Calidad

```bash
pytest -m "not real_model"
ruff check .
ruff format --check .
mypy src
```

Los tests normales usan un proveedor fake determinista y no requieren internet. Las pruebas reales se marcan con `@pytest.mark.real_model` y no forman parte de la CI habitual.

## Resultados verificados

Entorno de las verificaciones: Python 3.12.4, Windows 11, CPU, con dependencias instaladas en `.venv`.
La evaluación actual se ejecutó con el modelo real sobre los 5 documentos y 11 fragmentos
de `examples/docs`, usando 21 consultas y `top_k=5`. Los resultados son:

| Método | Recall@5 | MRR@5 |
|---|---:|---:|
| Semántico | 0.952381 | 0.861111 |
| TF-IDF | 0.904762 | 0.753968 |

Latencia media semántica observada: 0.013208 segundos. Estos números corresponden al
conjunto pequeño de demostración. La fragmentación cambió desde la evaluación inicial:
se excluyeron los encabezados sin cuerpo y una consulta cuya única etiqueta era un
encabezado vacío. Por ello, las métricas anteriores de 22 consultas y 15 fragmentos no
son directamente comparables con las actuales.

Verificaciones realizadas: suite offline de pytest (32 aprobados; 1 prueba marcada
`real_model` excluida), Ruff lint y formato, mypy, pruebas de caché incremental con fake,
`GET /health`, y una prueba del ciclo de vida que confirma una sola construcción del
proveedor por instancia de aplicación, incluso tras varias peticiones. La búsqueda y
evaluación se probaron además con el modelo real. La prueba de ciclo de vida no descarga
ni instancia los pesos reales.

## Arquitectura

Consulta [docs/architecture.md](docs/architecture.md) para detalles de diseño y límites.

## Evaluación

Consulta [docs/evaluation.md](docs/evaluation.md). El conjunto pequeño de consultas es demostrativo. Al ejecutar `docsearch evaluate`, se escriben métricas y configuración en `evaluation/results.json`, resumen en `evaluation/summary.md` y recuperaciones/relevancias/rangos por consulta en `evaluation/query_details.json`. `evaluation/results_initial.json` conserva la referencia anterior al cambio de fragmentación. Estos tres resultados actuales están excluidos por `.gitignore` para no actualizar artefactos medidos incidentalmente; se pueden agregar intencionalmente al publicar.

## Resolución de problemas

- Índice faltante: ejecuta primero el comando `index`.
- Índice incompatible: vuelve a indexar con el modelo y fragmentación actuales.
- Sin memoria: reduce el batch size y usa CPU.
- Índice corrupto: elimina el directorio `.docsearch` y indexa nuevamente.
- Sin acceso a internet: usa el flujo fake o un modelo ya descargado.

El proyecto usa MIT. Los artefactos `.docsearch`, cachés y pesos no deben subirse al repositorio.
