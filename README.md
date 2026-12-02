# Card_Fraud_Cost_Model

## Run the scoring API locally

From the repository root, install the dependencies, train the model, and start the API.

```sh
python -m pip install -r requirements.txt
python -m src.fraud.train
python -m uvicorn src.fraud.api:app
```

Training creates `models/fraud_model.joblib`. Train before running `python -m pytest` as well.

## Run with Docker

```sh
docker build -t card-fraud-api .
docker run --rm -p 127.0.0.1:8000:8000 card-fraud-api
```

The image trains the model during the build. Open [Swagger UI](http://localhost:8000/docs) to try `GET /health` and `POST /score`. A score request with a negative `amount` should return HTTP 422.
