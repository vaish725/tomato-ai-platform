FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY shared shared
COPY services services
# Hosts such as Railway inject PORT
CMD uvicorn services.gateway.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}
