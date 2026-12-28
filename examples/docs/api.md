# API local

## Inicio del servidor

Inicia la API con `docsearch serve --host 127.0.0.1 --port 8000`.
Ejecuta un único proceso para evitar cargar el modelo varias veces.

## Endpoints

`GET /health` confirma que el servicio está iniciado.
`POST /search` recibe `query` y `top_k` y devuelve fragmentos ordenados.
