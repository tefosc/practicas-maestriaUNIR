# Usamos una versión oficial y ligera de Python 3.10
FROM python:3.10-slim

# Establecemos el directorio de trabajo dentro del contenedor
WORKDIR /app

# Instalamos dependencias del sistema necesarias para librerías de Machine Learning
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copiamos primero el archivo de requerimientos (Optimiza el caché de Docker)
COPY requirements.txt .

# Instalamos las librerías de Python sin guardar caché para que la imagen pese menos
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el resto del código (main.py, categorias.json, etc.)
COPY . .

# Exponemos el puerto estándar de FastAPI
EXPOSE 7860

# Comando para iniciar la API cuando el contenedor despierte en Hugging Face Spaces 
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860 "]