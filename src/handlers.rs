//! API route handlers

use actix_web::{web, HttpResponse, Responder};
use std::sync::Arc;

use crate::models::{
    BatchEmbedRequest, BatchEmbedResponse, EmbedRequest, EmbedResponse, EmbeddingItem,
    ErrorResponse, LoadModelRequest, ModelInfo, ModelsResponse,
};
use crate::models::embedding::get_supported_models;
use crate::state::AppState;

/// POST /embed - Generate embedding for single text
pub async fn embed_text(
    data: web::Data<Arc<AppState>>,
    body: web::Json<EmbedRequest>,
) -> impl Responder {
    // Load requested model if specified and different from current
    if let Some(ref model_id) = body.model {
        let needs_load = {
            let current = data.current_model.read().unwrap();
            current.as_ref().map(|m| &m.model_id) != Some(model_id)
        };

        if needs_load {
            if let Err(e) = data.load_model(model_id) {
                return HttpResponse::BadRequest().json(ErrorResponse {
                    error: format!("Failed to load model: {}", e),
                });
            }
        }
    }

    match data.get_embedding(&body.text) {
        Ok((embedding, model_id, dimensions)) => HttpResponse::Ok().json(EmbedResponse {
            text: body.text.clone(),
            model: model_id,
            embedding,
            dimensions,
        }),
        Err(e) => HttpResponse::InternalServerError().json(ErrorResponse {
            error: e.to_string(),
        }),
    }
}

/// POST /embed/batch - Generate embeddings for multiple texts
pub async fn embed_batch(
    data: web::Data<Arc<AppState>>,
    body: web::Json<BatchEmbedRequest>,
) -> impl Responder {
    // Load requested model if specified
    if let Some(ref model_id) = body.model {
        let needs_load = {
            let current = data.current_model.read().unwrap();
            current.as_ref().map(|m| &m.model_id) != Some(model_id)
        };

        if needs_load {
            if let Err(e) = data.load_model(model_id) {
                return HttpResponse::BadRequest().json(ErrorResponse {
                    error: format!("Failed to load model: {}", e),
                });
            }
        }
    }

    match data.get_batch_embeddings(&body.texts) {
        Ok((embeddings, model_id, dimensions)) => {
            let items: Vec<EmbeddingItem> = body
                .texts
                .iter()
                .zip(embeddings.into_iter())
                .map(|(text, embedding)| EmbeddingItem {
                    text: text.clone(),
                    embedding,
                })
                .collect();

            HttpResponse::Ok().json(BatchEmbedResponse {
                model: model_id,
                embeddings: items,
                dimensions,
            })
        }
        Err(e) => HttpResponse::InternalServerError().json(ErrorResponse {
            error: e.to_string(),
        }),
    }
}

/// GET /models - List available models
pub async fn list_models(data: web::Data<Arc<AppState>>) -> impl Responder {
    let current = data.current_model.read().unwrap();
    let current_model = current.as_ref().map(|m| m.model_id.clone());

    let models: Vec<ModelInfo> = get_supported_models()
        .into_iter()
        .map(|m| ModelInfo {
            id: m.id.to_string(),
            name: m.name.to_string(),
            dimensions: m.dimensions,
            description: m.description.to_string(),
        })
        .collect();

    HttpResponse::Ok().json(ModelsResponse {
        models,
        current_model,
    })
}

/// POST /load-model - Load a specific model
pub async fn load_model(
    data: web::Data<Arc<AppState>>,
    body: web::Json<LoadModelRequest>,
) -> impl Responder {
    match data.load_model(&body.model) {
        Ok(_) => HttpResponse::Ok().json(serde_json::json!({
            "success": true,
            "message": format!("Model '{}' loaded successfully", body.model)
        })),
        Err(e) => HttpResponse::BadRequest().json(ErrorResponse {
            error: format!("Failed to load model: {}", e),
        }),
    }
}

/// GET /health - Health check endpoint
pub async fn health_check(data: web::Data<Arc<AppState>>) -> impl Responder {
    let current = data.current_model.read().unwrap();
    let model_loaded = current.is_some();
    let current_model = current.as_ref().map(|m| m.model_id.clone());

    HttpResponse::Ok().json(serde_json::json!({
        "status": "healthy",
        "service": "vector-embeddings-api",
        "model_loaded": model_loaded,
        "current_model": current_model
    }))
}
