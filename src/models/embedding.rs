//! Embedding model configuration and supported models registry

use fastembed::EmbeddingModel;

/// Configuration for a supported embedding model
pub struct SupportedModel {
    pub id: &'static str,
    pub name: &'static str,
    pub model_enum: EmbeddingModel,
    pub dimensions: usize,
    pub description: &'static str,
}

/// Returns the list of all supported embedding models
pub fn get_supported_models() -> Vec<SupportedModel> {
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

/// Find a model by its ID
pub fn find_model(model_id: &str) -> Option<SupportedModel> {
    get_supported_models().into_iter().find(|m| m.id == model_id)
}
