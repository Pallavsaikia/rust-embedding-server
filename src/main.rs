use actix_web::{web, App, HttpResponse, HttpServer, Responder};
use anyhow::Result;
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};

// ============= Request/Response Structures =============

#[derive(Deserialize)]
struct EmbedRequest {
    text: String,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct BatchEmbedRequest {
    texts: Vec<String>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Serialize)]
struct EmbedResponse {
    text: String,
    model: String,
    embedding: Vec<f32>,
    dimensions: usize,
}

#[derive(Serialize)]
struct BatchEmbedResponse {
    model: String,
    embeddings: Vec<EmbeddingItem>,
    dimensions: usize,
}

#[derive(Serialize)]
struct EmbeddingItem {
    text: String,
    embedding: Vec<f32>,
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    name: String,
    dimensions: usize,
    description: String,
}

#[derive(Serialize)]
struct ModelsResponse {
    models: Vec<ModelInfo>,
    current_model: Option<String>,
}

#[derive(Deserialize)]
struct LoadModelRequest {
    model: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

// ============= Model Definitions =============

struct SupportedModel {
    id: &'static str,
    name: &'static str,
    model_enum: EmbeddingModel,
    dimensions: usize,
    description: &'static str,
}

fn get_supported_models() -> Vec<SupportedModel> {
    vec![
        SupportedModel {
            id: "all-MiniLM-L6-v2",
            name: "MiniLM L6 v2",
            model_enum: EmbeddingModel::AllMiniLML12V2,
            dimensions: 384,
            description: "Fast and efficient, good for general purpose",
        },
        SupportedModel {
            id: "all-MiniLM-L12-v2",
            name: "MiniLM L12 v2",
            model_enum: EmbeddingModel::AllMiniLML12V2,
            dimensions: 384,
            description: "Slightly better quality, still fast",
        },
        SupportedModel {
            id: "bge-small-en-v1.5",
            name: "BGE Small English",
            model_enum: EmbeddingModel::BGESmallENV15,
            dimensions: 384,
            description: "High quality embeddings, optimized for retrieval",
        },
        SupportedModel {
            id: "bge-base-en-v1.5",
            name: "BGE Base English",
            model_enum: EmbeddingModel::BGEBaseENV15,
            dimensions: 768,
            description: "Better quality, larger dimensions",
        },
    ]
}

fn find_model(model_id: &str) -> Option<SupportedModel> {
    get_supported_models().into_iter().find(|m| m.id == model_id)
}

// ============= App State =============

struct LoadedModel {
    model: TextEmbedding,
    model_id: String,
    dimensions: usize,
}

struct AppState {
    current_model: RwLock<Option<LoadedModel>>,
}

impl AppState {
    fn new() -> Self {
        Self {
            current_model: RwLock::new(None),
        }
    }

    fn load_model(&self, model_id: &str) -> Result<()> {
        let supported = find_model(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        println!("📥 Loading model: {} ...", supported.name);

        let mut options = InitOptions::default();
        options.model_name = supported.model_enum;
        options.show_download_progress = true;
        
        let model = TextEmbedding::try_new(options)?;

        println!("✅ Model loaded successfully!");

        let mut current = self.current_model.write().unwrap();
        *current = Some(LoadedModel {
            model,
            model_id: model_id.to_string(),
            dimensions: supported.dimensions,
        });

        Ok(())
    }

    fn get_embedding(&self, text: &str) -> Result<(Vec<f32>, String, usize)> {
        let model = self.current_model.read().unwrap();
        match model.as_ref() {
            Some(m) => {
                let embeddings = m.model.embed(vec![text], None)?;
                let embedding = embeddings.into_iter().next().unwrap();
                Ok((embedding, m.model_id.clone(), m.dimensions))
            }
            None => Err(anyhow::anyhow!("No model loaded. Please load a model first.")),
        }
    }

    fn get_batch_embeddings(&self, texts: &[String]) -> Result<(Vec<Vec<f32>>, String, usize)> {
        let model = self.current_model.read().unwrap();
        match model.as_ref() {
            Some(m) => {
                let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
                let embeddings = m.model.embed(text_refs, None)?;
                Ok((embeddings, m.model_id.clone(), m.dimensions))
            }
            None => Err(anyhow::anyhow!("No model loaded. Please load a model first.")),
        }
    }
}

// ============= API Endpoints =============

async fn embed_text(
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

async fn embed_batch(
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

async fn list_models(data: web::Data<Arc<AppState>>) -> impl Responder {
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

async fn load_model(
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

async fn health_check(data: web::Data<Arc<AppState>>) -> impl Responder {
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

// ============= Main =============

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    println!("-- Vector Embeddings API");
    println!("========================");
    println!("");

    let app_state = Arc::new(AppState::new());

    // Pre-load default model
    println!("Pre-loading default model (all-MiniLM-L6-v2)...");
    match app_state.load_model("all-MiniLM-L6-v2") {
        Ok(_) => println!("Default model loaded!"),
        Err(e) => {
            println!("Failed to pre-load model: {}", e);
            println!("Models will be loaded on first request.");
        }
    }

    println!("");
    println!("--Server starting at http://127.0.0.1:8080");
    println!("");
    println!("--Endpoints:");
    println!("   POST /embed       - Generate embedding for single text");
    println!("   POST /embed/batch - Generate embeddings for multiple texts");
    println!("   GET  /models      - List available models");
    println!("   POST /load-model  - Load a specific model");
    println!("   GET  /health      - Health check");
    println!("");
    println!("--Example:");
    println!(r#"   curl -X POST http://127.0.0.1:8080/embed -H "Content-Type: application/json" \"#);
    println!(r#"        -d '{{"text": "Hello, world!", "model": "all-MiniLM-L6-v2"}}'"#);

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(app_state.clone()))
            .route("/embed", web::post().to(embed_text))
            .route("/embed/batch", web::post().to(embed_batch))
            .route("/models", web::get().to(list_models))
            .route("/load-model", web::post().to(load_model))
            .route("/health", web::get().to(health_check))
    })
    .bind("127.0.0.1:8080")?
    .run()
    .await
}
