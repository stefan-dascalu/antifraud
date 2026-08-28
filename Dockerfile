# use official lightweight python base image
FROM python:3.11-slim

# set working directory
WORKDIR /app

# install system build dependencies required by lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy project source code and trained model artifacts
COPY src/ ./src/
COPY data/models/ ./data/models/

# expose service port
EXPOSE 8000

# default command to start uvicorn production server
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
