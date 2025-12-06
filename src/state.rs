//! Application state management

use anyhow::Result;
use fastembed::{InitOptions, TextEmbedding};
use std::sync::RwLock;

use crate::models::embedding::{find_model, SupportedModel};

/// Represents a loaded embedding model
pub struct LoadedModel {
    pub model: TextEmbedding,
    pub model_id: String,
    pub dimensions: usize,
}

/// Application state holding the current model
pub struct AppState {
    pub current_model: RwLock<Option<LoadedModel>>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            current_model: RwLock::new(None),
        }
    }

    /// Load a model by ID
    pub fn load_model(&self, model_id: &str) -> Result<()> {
        let supported: SupportedModel = find_model(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        println!("Loading model: {} ...", supported.name);

        let mut options = InitOptions::default();
        options.model_name = supported.model_enum;
        options.show_download_progress = true;

        let model = TextEmbedding::try_new(options)?;

        println!("Model loaded successfully!");

        let mut current = self.current_model.write().unwrap();
        *current = Some(LoadedModel {
            model,
            model_id: model_id.to_string(),
            dimensions: supported.dimensions,
        });

        Ok(())
    }

    /// Generate embedding for a single text
    pub fn get_embedding(&self, text: &str) -> Result<(Vec<f32>, String, usize)> {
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

    /// Generate embeddings for multiple texts
    pub fn get_batch_embeddings(&self, texts: &[String]) -> Result<(Vec<Vec<f32>>, String, usize)> {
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

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}
