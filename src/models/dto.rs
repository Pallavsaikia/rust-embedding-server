//! Request and Response DTOs for the API

use serde::{Deserialize, Serialize};

// ============= Requests =============

#[derive(Deserialize)]
pub struct EmbedRequest {
    pub text: String,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Deserialize)]
pub struct BatchEmbedRequest {
    pub texts: Vec<String>,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Deserialize)]
pub struct LoadModelRequest {
    pub model: String,
}

// ============= Responses =============

#[derive(Serialize)]
pub struct EmbedResponse {
    pub text: String,
    pub model: String,
    pub embedding: Vec<f32>,
    pub dimensions: usize,
}

#[derive(Serialize)]
pub struct BatchEmbedResponse {
    pub model: String,
    pub embeddings: Vec<EmbeddingItem>,
    pub dimensions: usize,
}

#[derive(Serialize)]
pub struct EmbeddingItem {
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub dimensions: usize,
    pub description: String,
}

#[derive(Serialize)]
pub struct ModelsResponse {
    pub models: Vec<ModelInfo>,
    pub current_model: Option<String>,
}

#[derive(Serialize)]
pub struct ErrorResponse {
    pub error: String,
}
