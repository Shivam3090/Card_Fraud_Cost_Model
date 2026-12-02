FROM python:3.12-slim

WORKDIR /app
ENV MPLBACKEND=Agg

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ src/
RUN python -m src.fraud.train

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
