"""
API de Clasificación Semántica Zero-Shot
Maestría en IA — Clasificación por Similitud de Embeddings

Arquitectura: SentenceTransformers + Cosine Similarity (100% local, sin APIs externas)
Modelo: paraphrase-multilingual-MiniLM-L12-v2
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Configuración global ──────────────────────────────────────────────────────

CATEGORIAS_PATH = Path("categorias.json")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
UMBRAL_SIMILITUD = 0.40   # Por debajo del 40% → requiere revisión humana
TOP_K = 3                 # Número de categorías más cercanas a devolver

# Contenedor de estado compartido entre requests (modelo + categorías en RAM)
app_state: dict[str, Any] = {
    "modelo": None,
    "categorias": {},
}

# ─── Persistencia ligera (JSON) ────────────────────────────────────────────────

def cargar_categorias() -> dict[str, str]:
    """
    Lee categorias.json y retorna su contenido como diccionario.
    Si el archivo no existe o está vacío, lo crea con un objeto JSON vacío.
    """
    if not CATEGORIAS_PATH.exists() or CATEGORIAS_PATH.stat().st_size == 0:
        CATEGORIAS_PATH.write_text("{}", encoding="utf-8")
        return {}
    return json.loads(CATEGORIAS_PATH.read_text(encoding="utf-8"))


def guardar_categorias(categorias: dict[str, str]) -> None:
    """Escribe el diccionario de categorías en disco con formato legible."""
    CATEGORIAS_PATH.write_text(
        json.dumps(categorias, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

# ─── Ciclo de vida de FastAPI ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Bloque de arranque/apagado de la aplicación.
    - STARTUP: carga el modelo de embeddings y restaura categorías desde disco.
    - SHUTDOWN: libera recursos (el GC de Python maneja la memoria del modelo).
    """
    print(f"[STARTUP] Cargando modelo '{MODEL_NAME}' (primera vez puede tomar un momento)...")
    app_state["modelo"] = SentenceTransformer(MODEL_NAME)
    print("[STARTUP] Modelo listo.")

    app_state["categorias"] = cargar_categorias()
    n = len(app_state["categorias"])
    print(f"[STARTUP] {n} categoría(s) restaurada(s) desde '{CATEGORIAS_PATH}'.")

    yield  # La API comienza a aceptar requests a partir de aquí

    print("[SHUTDOWN] API detenida correctamente.")


# ─── Instancia principal de FastAPI ───────────────────────────────────────────

app = FastAPI(
    title="Clasificador Semántico de Embudos de Ventas",
    description=(
        "Clasificación Zero-Shot usando embeddings locales. "
        "No requiere reentrenamiento cuando cambian los embudos."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ─── Esquemas de datos (Pydantic) ──────────────────────────────────────────────

class CategoriaInput(BaseModel):
    nombre_embudo: str = Field(
        ...,
        min_length=1,
        description="Nombre único del embudo o categoría de ventas.",
        examples=["Interés en Crédito Hipotecario"],
    )
    descripcion: str = Field(
        ...,
        min_length=5,
        description="Descripción semántica que define qué mensajes pertenecen a este embudo.",
        examples=["El cliente pregunta por préstamos para comprar casa o departamento."],
    )


class MensajeInput(BaseModel):
    mensaje: str = Field(
        ...,
        min_length=1,
        description="Texto libre del cliente que se desea clasificar.",
        examples=["Hola, quiero saber cuánto me prestarían para un departamento."],
    )


class ResultadoCategoria(BaseModel):
    nombre_embudo: str
    similitud: float = Field(description="Porcentaje de similitud (0–100).")
    descripcion: str


class PrediccionResponse(BaseModel):
    mensaje_original: str
    top_3: list[ResultadoCategoria]
    mejor_match: str
    mejor_similitud: float = Field(description="Porcentaje de la mejor coincidencia.")
    accion_sugerida: str = Field(
        description="'Asignación Automática' si similitud ≥ 40%, 'Revisión Humana' si no."
    )


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/categorias",
    summary="Lista todas las categorías registradas",
    response_model=dict[str, str],
    tags=["Gestión de Categorías"],
)
def listar_categorias() -> dict[str, str]:
    """
    Devuelve el diccionario completo `{nombre_embudo: descripcion}`.
    El contenido se lee desde la RAM (sincronizado con categorias.json al arranque).
    """
    return app_state["categorias"]


@app.post(
    "/agregar-categoria",
    summary="Agrega o actualiza un embudo de ventas",
    status_code=201,
    tags=["Gestión de Categorías"],
)
def agregar_categoria(body: CategoriaInput) -> dict[str, str]:
    """
    Registra un nuevo embudo con su descripción semántica y lo persiste en disco.
    Si el nombre ya existe, sobreescribe la descripción (comportamiento upsert).
    """
    es_actualizacion = body.nombre_embudo in app_state["categorias"]

    app_state["categorias"][body.nombre_embudo] = body.descripcion
    guardar_categorias(app_state["categorias"])

    accion = "actualizada" if es_actualizacion else "creada"
    return {
        "status": "ok",
        "mensaje": f"Categoría '{body.nombre_embudo}' {accion} exitosamente.",
        "total_categorias": str(len(app_state["categorias"])),
    }


@app.post(
    "/predecir",
    summary="Clasifica un mensaje de cliente por similitud semántica",
    response_model=PrediccionResponse,
    tags=["Clasificación"],
)
def predecir(body: MensajeInput) -> PrediccionResponse:
    """
    Pipeline de clasificación Zero-Shot:

    1. Codifica el mensaje entrante como un vector de embeddings.
    2. Codifica las descripciones de todas las categorías guardadas.
    3. Calcula la Similitud del Coseno entre el mensaje y cada categoría.
    4. Retorna el Top-3 ordenado de mayor a menor similitud.
    5. Aplica la regla de negocio: >= 40% → Asignación Automática, si no → Revisión Humana.
    """
    categorias: dict[str, str] = app_state["categorias"]
    modelo: SentenceTransformer = app_state["modelo"]

    if not categorias:
        raise HTTPException(
            status_code=422,
            detail=(
                "No hay categorías registradas. "
                "Usa el endpoint POST /agregar-categoria para añadir embudos primero."
            ),
        )

    # --- Paso 1: embedding del mensaje del cliente ---
    # shape resultante: (1, embedding_dim)
    vector_mensaje = modelo.encode([body.mensaje])

    # --- Paso 2: embeddings de todas las descripciones de categorías ---
    nombres: list[str] = list(categorias.keys())
    descripciones: list[str] = [categorias[n] for n in nombres]
    # shape resultante: (n_categorias, embedding_dim)
    vectores_categorias = modelo.encode(descripciones)

    # --- Paso 3: similitud del coseno (mensaje vs. cada categoría) ---
    # cosine_similarity devuelve shape (1, n_categorias); [0] la aplana a (n_categorias,)
    similitudes: np.ndarray = cosine_similarity(vector_mensaje, vectores_categorias)[0]

    # --- Paso 4: ordenar y extraer Top-K ---
    k = min(TOP_K, len(nombres))
    indices_top = np.argsort(similitudes)[::-1][:k]

    top_resultados: list[ResultadoCategoria] = [
        ResultadoCategoria(
            nombre_embudo=nombres[idx],
            # Multiplicamos por 100 para expresar como porcentaje con 2 decimales
            similitud=round(float(similitudes[idx]) * 100, 2),
            descripcion=descripciones[idx],
        )
        for idx in indices_top
    ]

    # --- Paso 5: regla de negocio sobre el mejor resultado ---
    mejor = top_resultados[0]
    accion_sugerida = (
        "Asignación Automática"
        if mejor.similitud >= UMBRAL_SIMILITUD * 100  # compara en escala 0–100
        else "Revisión Humana"
    )

    return PrediccionResponse(
        mensaje_original=body.mensaje,
        top_3=top_resultados,
        mejor_match=mejor.nombre_embudo,
        mejor_similitud=mejor.similitud,
        accion_sugerida=accion_sugerida,
    )


# ─── Health-check mínimo ───────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"status": "ok", "docs": "/docs"}
