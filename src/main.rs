//! Vector Embeddings API Server
//! 
//! A high-performance API for generating text embeddings using
//! sentence-transformer models via ONNX Runtime.

mod handlers;
mod models;
mod state;

use actix_web::{web, App, HttpServer};
use std::sync::Arc;

use handlers::{embed_batch, embed_text, health_check, list_models, load_model};
use state::AppState;

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    println!("-- Vector Embeddings API");
    println!("========================");
    println!();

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

    println!();
    println!("-- Server starting at http://127.0.0.1:8080");
    println!();
    println!("-- Endpoints:");
    println!("   POST /embed       - Generate embedding for single text");
    println!("   POST /embed/batch - Generate embeddings for multiple texts");
    println!("   GET  /models      - List available models");
    println!("   POST /load-model  - Load a specific model");
    println!("   GET  /health      - Health check");
    println!();
    println!("-- Example:");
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
