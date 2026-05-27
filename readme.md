# Clasificacion por similitud

API de clasificacion semantica zero-shot basada en embeddings locales.

Modelo: `paraphrase-multilingual-MiniLM-L12-v2` (SentenceTransformers)

## Requisitos

- Python 3.10+ (recomendado)

## Instalacion

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Ejecucion

```powershell
uvicorn main:app --reload
```

La API queda disponible en:

- `http://127.0.0.1:8000`
- Documentacion Swagger: `http://127.0.0.1:8000/docs`

## Endpoints

- `GET /categorias` lista todas las categorias registradas.
- `POST /agregar-categoria` agrega o actualiza una categoria.
- `POST /predecir` clasifica un mensaje por similitud semantica.

## Pruebas rapidas

Ingresen a la documentacion interactiva en `http://127.0.0.1:8000/docs` y prueben los endpoints desde ahi.

## Estructura

- `main.py`: API FastAPI y logica de clasificacion.
- `categorias.json`: persistencia ligera de categorias.
- `requirements.txt`: dependencias de Python.

## Notas

- El umbral de similitud y el Top-K se configuran en `main.py`.
- Si `categorias.json` esta vacio, la API retorna 422 en `/predecir`.
