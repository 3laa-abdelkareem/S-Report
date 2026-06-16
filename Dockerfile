FROM python:3.10-slim

# install system packages
RUN apt-get update && apt-get install -y \
    ffmpeg \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy app files
COPY app.py .
COPY best_model.pkl .

EXPOSE 7860

CMD ["python", "app.py"]
