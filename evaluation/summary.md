# Resumen de evaluación

- Modelo: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Consultas: `21`
- top-k: `5`
- Python: `3.12.4` (`Windows-11-10.0.26300-SP0`)
- Fragmentos: `11`
- Huella del corpus: `88ca6e78cea946fbe2fc8e4c15aa8b73c1e38abb12c5461c8dfc36f696cd966e`

## Métricas

- Semántica Recall@k: `0.952381`
- Semántica MRR@k: `0.861111`
- Latencia media: `0.013208` segundos
- TF-IDF Recall@k: `0.904762`
- TF-IDF MRR@k: `0.753968`

## Limitaciones

El conjunto pequeño es demostrativo y no constituye un benchmark general. El conjunto de fragmentos cambió respecto de la evaluación inicial al quitar fragmentos compuestos solo por encabezados.

Los rangos y resultados individuales están en `query_details.json`.
