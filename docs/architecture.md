# Arquitectura

`docsearch` separa ingesta, embeddings, almacenamiento, servicios y presentación.

- `ingestion`: descubre Markdown, conserva rutas relativas y produce fragmentos con sección.
- `embeddings`: define una interfaz mínima y proporciona Sentence Transformers en CPU.
- `storage`: persiste fragmentos, embeddings normalizados y metadatos en NumPy y JSON.
- `services`: reutilizan ingesta, proveedor y almacenamiento desde la CLI y la API.
- `evaluation`: mide el modelo semántico frente a TF-IDF con las mismas consultas y fragmentos.

## Índice

El índice contiene `manifest.json`, `chunks.json`, `embeddings.npy` y una caché de vectores.
Los archivos temporales se validan antes de sustituir las publicaciones existentes.
No existe bloqueo interproceso; procesos concurrentes pueden perder la última publicación ganadora.

La indexación informa documentos Markdown leídos, fragmentos presentes al final,
embeddings reutilizados desde caché, embeddings calculados en esa pasada y IDs de
fragmentos que estaban en el índice anterior y ya no aparecen. Una edición del contenido
que conserve el mismo ID se cuenta como cálculo nuevo, no como fragmento retirado.
La reutilización requiere coincidencia de contenido, modelo, revisión, dimensión y
configuración de fragmentación.

## Markdown

Se procesan archivos UTF-8 con extensión `.md`. Los enlaces simbólicos no se siguen.
Se conservan encabezados, pero el Markdown no se convierte a HTML y tablas o listas complejas pueden dividirse aproximadamente.
