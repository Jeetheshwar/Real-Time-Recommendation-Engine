# Real-Time Recommendation Engine

A low-latency (<85ms), hybrid recommendation system built with **FastAPI**, **Kafka**, **Redis**, **Matrix Factorization**, and **XGBoost**.

## 🚀 Architecture

The system consists of four main components:
1.  **Data Pipeline**: Real-time user event streaming (Kafka) and feature storage (Redis).
2.  **Model Training**: Hybrid approach using Matrix Factorization (Candidate Generation) and XGBoost (Re-ranking).
3.  **Serving Layer**: High-performance FastAPI application.
4.  **Monitoring**: Real-time metrics with Prometheus and Grafana.

## 🏗️ Architecture

```mermaid
graph TD
    User([User]) -->|Events| API[FastAPI /recommend]
    User -->|Stream| Producer[Kafka Producer sim]
    Producer -->|Topic: user_events| Kafka[Apache Kafka]
    Kafka -->|Consume| Consumer[Kafka Consumer]
    Consumer -->|Update| Redis[(Redis Feature Store)]
    API -->|Fetch Features| Redis
    API -->|Log Metrics| Prom[Prometheus]
    Prom -->|Visualize| Grafana[Grafana]
    subgraph Offline Training
    Training[train_models.py] -->|Save| Artifacts[Model .pkl]
    Artifacts -->|Load| API
    end
```

## 🛠️ Tech Stack

-   **Language**: Python 3.12+
-   **API**: FastAPI
-   **Streaming**: Apache Kafka (Confluent)
-   **Database**: Redis (Feature Store)
-   **ML**: Scikit-Learn (TruncatedSVD), XGBoost
-   **Infrastructure**: Docker & Docker Compose
-   **Monitoring**: Prometheus, Grafana

## 📦 Installation

### Prerequisites
-   Docker Desktop installed and running.
-   Python 3.10+

### Setup
1.  **Clone the repository**:
    ```bash
    git clone <repo-url>
    cd R-TRE
    ```

2.  **Start Infrastructure** (Kafka, Redis, Prometheus, Grafana):
    ```bash
    docker-compose up -d
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃‍♂️ Usage

### 1. Train Models
Generate synthetic data and train the initial models (saved to `models/`):
```bash
python models/train_models.py
```

### 2. Start the API
Launch the FastAPI server:
```bash
cd app
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`.

### 3. Run Data Pipeline (Optional)
To simulate real-time traffic and update user profiles:
-   **Producer** (Simulates clicks): `python pipeline/producer.py`
-   **Consumer** (Updates Redis): `python pipeline/consumer.py`

## 📡 API Endpoints

-   **GET** `/recommend/{user_id}`
    -   Returns top 5 item recommendations for the given user.
    -   Example: `http://localhost:8000/recommend/10`
    -   Response:
    ```json
    {
        "user_id": 10,
        "recommendations": [86, 98, 47, 13, 76],
        "latency_ms": 5.37
    }
    ```

-   **GET** `/health`
    -   Health check endpoint.

## 📊 Monitoring

-   **Prometheus**: [http://localhost:9090](http://localhost:9090)
-   **Grafana**: [http://localhost:3000](http://localhost:3000) (Default login: `admin` / `admin`)

## 🧪 Testing

Run strict unit and integration tests using `pytest`:
```bash
python -m pytest
```

## 🔮 Future Improvements (Roadmap)

To make this project production-ready, the following features are planned:
-   [x] **Unit & Integration Tests**: Add `pytest` for robust code verification.
-   [ ] **Real Dataset**: Replace synthetic data with the MovieLens 100k dataset.
-   [ ] **CI/CD**: Implement GitHub Actions for automated testing and linting.
-   [ ] **Deployment**: Container orchestration using Kubernetes (K8s).
