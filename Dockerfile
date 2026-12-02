FROM python:3.15-slim

WORKDIR /app

# Install service + test dependencies.
COPY requirements.txt ./requirements.txt
COPY ml_service/requirements.txt ./ml_service/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -r ml_service/requirements.txt

COPY . .

CMD ["pytest", "tests/", "-v"]
