# Documento Técnico: Clasificador de Leads con Inteligencia Semántica (Zero-Shot)

## 1. Resumen Ejecutivo

**Objetivo general:** Diseñar e implementar un microservicio de Inteligencia Artificial capaz de enrutar automáticamente los mensajes iniciales de clientes hacia distintos embudos de ventas, adaptándose dinámicamente a cambios en el modelo de negocio sin necesidad de reentrenamientos.

**Resumen de la solución:** Tras evaluar algoritmos clásicos, se evolucionó hacia una arquitectura de **Clasificación por Similitud Semántica (Zero-Shot Classification)**. Se desarrolló una API RESTful ("Caja Negra") que utiliza Modelos de Lenguaje (LLMs locales) para convertir el texto en vectores matemáticos (Embeddings) y calcular la distancia semántica entre el mensaje del cliente y las descripciones de las categorías del CRM, logrando una clasificación multilingüe y en tiempo real.

## 2. Especificaciones Funcionales del Sistema

- **Categorías de clasificación definidas:** El sistema es **dinámico**. Inició con las categorías base (Leads Sitios Web, Leads en Frío, Leads kOMMO, Proveedores, Proyectos/Implementación, Reactivación, Soporte y Recurrentes, Ventas Nuevas Oportunidades, Woocommerce pipeline), pero permite la creación, modificación o eliminación de categorías en tiempo real inyectando texto descriptivo.
- **Umbral de precisión (Métricas):** Al utilizar un modelo pre-entrenado masivo (`paraphrase-multilingual-MiniLM-L12-v2`), la métrica de evaluación principal cambia de _Accuracy_ clásica a **Similitud del Coseno (Cosine Similarity)**.
- **Flujo de decisión (Umbral de Similitud):**
  - **Alta certeza (Similitud ≥ 40%):** El mensaje coincide semánticamente con una categoría y se etiqueta como _"Asignación Automática"_.
  - **Baja certeza (Similitud < 40%):** El mensaje aborda temas no previstos o ambiguos, etiquetándose como _"Revisión Humana Requerida"_.
- **Protocolo de manejo de errores y evolución:**
  - _Contexto de evolución:_ La arquitectura inicial (Random Forest) requería grandes volúmenes de datos históricos (Dataset) y sufría de solapamiento de clases.
  - _Solución actual:_ Si un cliente envía un mensaje ambiguo o una solicitud múltiple (ej. "quiero web y diseño"), el modelo no falla, sino que devuelve un Top 3 de probabilidades dividiendo los porcentajes de similitud semántica. Las excepciones de sistema devuelven un código HTTP 422 o 500 estándar.

### 2.5 Justificación de Cambio de Infraestructura en Pruebas (Render a Hugging Face Spaces)

Durante la fase de despliegue del prototipo funcional, se realizó un intento inicial de implementación en la capa gratuita (Free Tier) de Render.com. Dicho entorno presentó un fallo crítico de ejecución del tipo _Out of Memory (OOM)_, interrumpiendo el despliegue al exceder el límite estricto de 512 MB de memoria RAM asignada por la plataforma.

El análisis de registros (logs) determinó que el modelo semántico multilingüe (`paraphrase-multilingual-MiniLM-L12-v2`) requiere un piso operativo de entre 1.2 GB y 1.5 GB de RAM para inicializar sus pesos vectoriales en memoria.

Ante esta limitación de recursos y manteniendo la directriz de no incurrir en gastos financieros personales, se tomó la decisión arquitectónica de migrar el entorno de pruebas hacia **Hugging Face Spaces (Docker SDK)**. Esta plataforma otorga un entorno optimizado para Machine Learning con 16 GB de memoria RAM y 2 vCPUs en su capa gratuita, permitiendo una tasa de transferencia e inferencia de milisegundos sin riesgo de degradación del servicio por falta de hardware.

## 3. Redacción Técnica de Integración

- **Entorno de Pruebas Actual (Prototipo Live):**
  - Se ha habilitado un entorno _Free Tier_ temporal (16GB RAM) en Hugging Face Spaces para la validación del modelo.
  - **Acceso interactivo (Swagger UI):** `https://assdev-ij-clasificador-ia.hf.space/docs`
- **Stack Tecnológico:** Python 3.10+, `sentence-transformers` (Generación de Embeddings locales)...
- **Stack Tecnológico:** Python 3.10+, `sentence-transformers` (Generación de Embeddings locales), `numpy` / `scikit-learn` (Cálculo de Similitud del Coseno), `FastAPI` + `Uvicorn` (API REST), `Docker` (Contenerización).
- **Estructura de la API Expuesta:**
  - **POST `/predecir`**:
    - _Entrada:_ `{"mensaje": "texto del cliente"}`
    - _Proceso:_ Vectoriza el mensaje y calcula la distancia espacial contra los vectores de las categorías.
    - _Salida:_ `{"mensaje_original": "...", "accion_sugerida": "...", "predicciones_top_3": [{"embudo": "Consultoría SEO", "similitud_porcentaje": 85.5}]}`
  - **POST `/add-categories`**:
    - _Entrada:_ `{"nombre_embudo": "str", "descripcion_semantica": "str"}`
    - _Función:_ Genera el embedding de la nueva categoría y lo guarda en memoria para uso inmediato, sin requerir reentrenamiento.
- **Dependencias de datos externos:** La API es independiente. Kommo o ClickUp deben actuar como clientes HTTP enviando el texto mediante Webhooks.
- **Proceso de inferencia en producción:**
  - _Flujo operativo:_ Entrada de lead en Kommo -> Disparo de Webhook -> API calcula similitud semántica (latencia < 200ms) -> Retorno de JSON -> Asignación en CRM.
  - _Despliegue:_ El sistema está contenerizado en Docker. Actualmente en ambiente de pruebas (Free Tier). Para paso a producción total, requiere un servidor o PaaS con mínimo 2GB a 4GB de RAM para mantener el modelo de _sentence-transformers_ activo en memoria.
- **Mecanismo de Feedback Loop:** A diferencia del ML tradicional, si el modelo falla repetidamente en una categoría, no se necesitan nuevos CSVs. El operador solo debe enriquecer la _"descripción semántica"_ de dicha categoría en el endpoint `/add-categories` añadiendo las palabras o intenciones que los clientes están usando.
- **Consideraciones de privacidad:** El procesamiento es 100% local. No se realizan llamadas a APIs externas (ej. OpenAI), garantizando que los datos de los clientes no abandonan la infraestructura asignada.

## 4. Perfil de Mantenimiento

Para el mantenimiento de esta solución se requiere un perfil de **Backend Developer / Machine Learning Engineer (Junior-Mid)** con dominio en: Python, FastAPI, entornos Docker, y nociones de NLP moderno (Embeddings y Zero-Shot Classification). No se requiere experiencia en entrenamiento tradicional de modelos.

## 5. Recomendaciones Finales

- **Limitaciones conocidas:** El sistema no memoriza historiales de conversación, evalúa el mensaje inicial de forma aislada. Si la descripción de una categoría es demasiado genérica (ej. "Ventas"), puede atraer tráfico incorrecto. Las descripciones deben ser específicas.
- **Volumen de datos:** **Cero (0) datos históricos requeridos** para crear o mantener clases. El modelo requiere únicamente redacciones descriptivas claras.
- **Recomendaciones para Integración:** Centralizar las reglas de negocio en un middleware (Make / Zapier). La API solo debe realizar el cálculo matemático; la lógica de mover tarjetas en Kommo o crear tareas en ClickUp debe recaer en el middleware.
- **Próximos pasos técnicos en producción:**
  1. Migrar la infraestructura actual (Free Tier) a un servidor con capacidad de memoria suficiente (ej. Railway Plan Hobby o AWS EC2 t3.medium).
  2. Implementar un almacenamiento vectorial liviano (ej. FAISS o ChromaDB) en caso de que las categorías superen las 100 opciones, para mantener tiempos de respuesta de milisegundos.
