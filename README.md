# Rust Embedding Server

A high-performance, self-hosted API for generating vector embeddings from text, built with **Rust**, **Actix-web**, and **FastEmbed**.

This server runs local inference using ONNX Runtime, supporting popular Hugging Face sentence-transformer models without requiring external API keys or GPUs.

## 🚀 Features

- **Local Inference**: Runs entirely on your machine/server using ONNX Runtime.
- **Multiple Models**: Support for MiniLM, BGE, and other popular embedding models.
- **High Performance**: Built with Rust and optimized for CPU inference.
- **Batch Processing**: Generate embeddings for multiple texts in a single request.
- **Hot-Swapping**: Switch models at runtime via API.

## 🛠️ Tech Stack

- **Language**: Rust
- **Framework**: Actix-web
- **ML Engine**: FastEmbed (wraps ONNX Runtime)

## 🏁 Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) installed.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Pallavsaikia/rust-embedding-server.git
   cd rust-embedding-server
   ```

2. Run the server:
   ```bash
   cargo run --release
   ```

The server will start at `http://127.0.0.1:8080`. Note: The first run will download the default model (MiniLM L6 v2).

## 📖 API Documentation

### 1. Generate Embedding
**Endpoint**: `POST /embed`

Generate a vector embedding for a single string.

**Request:**
```json
{
  "text": "Hello, world!",
  "model": "all-MiniLM-L6-v2" // Optional
}
```

**Response:**
```json
{
  "text": "Hello, world!",
  "model": "all-MiniLM-L6-v2",
  "embedding": [0.012, -0.045, ... ],
  "dimensions": 384
}
```

---

### 2. Batch Embeddings
**Endpoint**: `POST /embed/batch`

Generate embeddings for a list of strings (more efficient).

**Request:**
```json
{
  "texts": ["Hello world", "Rust is fast"],
  "model": "all-MiniLM-L6-v2" // Optional
}
```

---

### 3. List Models
**Endpoint**: `GET /models`

Returns list of supported models and the currently loaded model.

**Response:**
```json
{
  "models": [
    {
      "id": "all-MiniLM-L6-v2",
      "name": "MiniLM L6 v2",
      "dimensions": 384,
      "description": "Fast and efficient..."
    },
    ...
  ],
  "current_model": "all-MiniLM-L6-v2"
}
```

---

### 4. Load Model
**Endpoint**: `POST /load-model`

Switch the active model on the server.

**Request:**
```json
{
  "model": "bge-small-en-v1.5"
}
```

---

### 5. Health Check
**Endpoint**: `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "service": "vector-embeddings-api",
  "model_loaded": true,
  "current_model": "all-MiniLM-L6-v2"
}
```

## 📦 Supported Models

The following models are currently configured:

- **MiniLM L6 v2** (`all-MiniLM-L6-v2`): 384d - Fast, good general purpose.
- **MiniLM L12 v2** (`all-MiniLM-L12-v2`): 384d - Slightly better quality.
- **BGE Small** (`bge-small-en-v1.5`): 384d - High quality, optimized for retrieval.
- **BGE Base** (`bge-base-en-v1.5`): 768d - Larger dimensions, better semantic understanding.

## 📄 License

MIT
