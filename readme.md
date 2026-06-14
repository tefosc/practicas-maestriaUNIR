# Clasificación por Similitud Semántica

API de clasificación semántica zero-shot basada en embeddings locales. Diseñada para enrutar leads de forma dinámica sin necesidad de reentrenamiento clásico.

Modelo: `paraphrase-multilingual-MiniLM-L12-v2` (SentenceTransformers)

## Entorno de Pruebas (Live)

La API se encuentra actualmente desplegada y funcional en:

- **URL Base:** `https://huggingface.co/spaces/ASSDev/ij-clasificador-ia`
- **Documentación Interactiva (Swagger):** `https://assdev-ij-clasificador-ia.hf.space/docs`

---

## Ejecución Local (Desarrollo)

### Opción A: Usando Docker (Recomendado)

Asegúrate de tener Docker instalado y ejecutándose en tu máquina.

```bash
# 1. Construir la imagen
docker build -t caja-negra-ia .

# 2. Levantar el contenedor (Nota: el puerto cambió a 7860 por Hugging Face)
docker run -p 7860:7860 caja-negra-ia
```

La API quedará disponible localmente en: `http://localhost:7860/docs`.

### Opción B: Entorno Virtual (Python puro)

Requiere Python 3.10 o superior.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

---

## 🔌 Endpoints Principales

- `GET /categorias`: Lista todas las categorías comerciales registradas actualmente en el sistema y sus descripciones semánticas.
- `POST /add-categories`: Agrega una nueva categoría o actualiza una existente. Recibe el nombre del embudo y una descripción natural. Genera el embedding en memoria instantáneamente.
- `POST /predecir`: Recibe el mensaje del cliente y lo clasifica midiendo la distancia del coseno contra todas las categorías existentes. Retorna el Top 3 de predicciones y sugiere si requiere revisión humana (Umbral < 40%).

---

## 📁 Estructura del Proyecto

- `main.py`: Core de la API (FastAPI) y lógica matemática de similitud espacial.
- `Dockerfile`: Receta de contenerización para el despliegue en la nube.
- `categorias.json`: Archivo de persistencia ligera. Almacena las categorías creadas para no perderlas al reiniciar el contenedor.
- `requirements.txt`: Dependencias de Python requeridas para la ejecución.

---

## ⚠️ Notas Técnicas

- El **umbral de similitud** y el límite del Top-K de respuestas se configuran directamente en el código fuente (`main.py`).
- Si el archivo `categorias.json` está completamente vacío, la API retornará un error `422 Unprocessable Entity` al intentar usar el endpoint `/predecir`, ya que el cálculo requiere al menos un vector de destino.
