# Evaluación

Cada consulta incluye `id`, `query` y `relevant_chunk_ids`.

- **Recall@k**: relevantes recuperados en el top-k dividido por total de relevantes etiquetados.
- **MRR@k**: promedio del inverso de la posición del primer resultado relevante; cero si no aparece.

Se usa el mismo corpus y los mismos fragmentos para los embeddings semánticos y TF-IDF.
El corpus incluido es ficticio y demostrativo. Las métricas no son un benchmark general.
La fragmentación actual omite secciones que solo tienen encabezados y agrega el camino
jerárquico de encabezados a fragmentos informativos. Por ese cambio, el conjunto de
fragmentos ya no es el conjunto de la evaluación inicial; no deben compararse las métricas
como si solo hubiera cambiado el ranking.

`evaluation/results_initial.json` conserva las métricas previas. La evaluación actual
guarda los IDs recuperados, IDs relevantes y rangos por consulta en
`evaluation/query_details.json`. TF-IDF y semántico comparten los mismos fragmentos.

Al regenerar el índice, los IDs antiguos se invalidan por versión de fragmentación.
Los IDs de las secciones con texto se reasignaron a su encabezado jerárquico equivalente.
Se quitaron cuatro fragmentos de solo encabezado. La consulta q21 se retiró porque su
única etiqueta apuntaba al encabezado vacío `API local`, que no afirmaba que la API
debiera o no exponerse; la intención no tenía un fragmento textual sustentable en este
corpus. Las otras etiquetas se mantuvieron en su sección de contenido correspondiente.
Como q21 se excluyó y cambiaron los fragmentos, las métricas nuevas no son una
comparación estrictamente equivalente con la referencia de 22 consultas.

Ejecuta:

```bash
docsearch evaluate ./evaluation/queries.jsonl --index-dir ./.docsearch --top-k 5
```
