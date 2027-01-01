//! # plato-jepa-dual
//!
//! **Dual-Database JEPA**: a novel architecture where inputs and outputs are
//! embedded into *separate* vector databases, and intelligence lives in the
//! cross-database comparison function.
//!
//! Standard JEPA forces both perception and prediction into one latent space.
//! Here, the input and output spaces remain separate, and the *mapping between
//! them* IS the learned behavior.
//!
//! ## Key innovation
//!
//! The comparison method (`ComparisonMethod`) is the model. It can be a linear
//! projection, cosine similarity with learned weights, attention-style
//! cross-database lookup, or K-nearest-neighbors across databases.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use uuid::Uuid;

/// Why a plug-in call refused a vector, a model, or a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JepaError {
    EmptyDimension,
    DimensionMismatch { expected: usize, got: usize },
    NonFinite,
    Shape(String),
    Io(String),
    Json(String),
}

impl fmt::Display for JepaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDimension => write!(f, "dimension must be at least 1"),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "expected dimension {expected}, got {got}")
            }
            Self::NonFinite => write!(f, "vector contains a non-finite value"),
            Self::Shape(detail) => write!(f, "shape mismatch: {detail}"),
            Self::Io(detail) => write!(f, "io error: {detail}"),
            Self::Json(detail) => write!(f, "json error: {detail}"),
        }
    }
}

impl std::error::Error for JepaError {}

fn check_vector(vector: &[f64], expected: Option<usize>) -> Result<(), JepaError> {
    if vector.is_empty() {
        return Err(JepaError::EmptyDimension);
    }
    if let Some(expected) = expected {
        if vector.len() != expected {
            return Err(JepaError::DimensionMismatch {
                expected,
                got: vector.len(),
            });
        }
    }
    if vector.iter().any(|x| !x.is_finite()) {
        return Err(JepaError::NonFinite);
    }
    Ok(())
}

fn check_matrix(
    matrix: &[Vec<f64>],
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<(), JepaError> {
    if matrix.len() != rows {
        return Err(JepaError::Shape(format!(
            "{name} has {} rows, expected {rows}",
            matrix.len()
        )));
    }
    for (i, row) in matrix.iter().enumerate() {
        if row.len() != cols {
            return Err(JepaError::Shape(format!(
                "{name} row {i} has length {}, expected {cols}",
                row.len()
            )));
        }
        if row.iter().any(|x| !x.is_finite()) {
            return Err(JepaError::NonFinite);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// A vector in perception space — encodes "what was sensed".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptionVector {
    pub id: Uuid,
    pub vector: Vec<f64>,
    pub source_tiles: Vec<String>,
    pub room_id: String,
    pub timestamp: u64,
}

/// A vector in prediction space — encodes "what to predict/do".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionVector {
    pub id: Uuid,
    pub vector: Vec<f64>,
    pub predicted_value: f64,
    pub confidence: f64,
    pub room_id: String,
    pub timestamp: u64,
}

/// The perception database — stores all observed states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptionDB {
    pub vectors: Vec<PerceptionVector>,
    pub dimension: usize,
    pub index: HashMap<Uuid, usize>,
}

/// The prediction database — stores all predictions/actions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionDB {
    pub vectors: Vec<PredictionVector>,
    pub dimension: usize,
    pub index: HashMap<Uuid, usize>,
}

/// Cross-database comparison result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossDBMatch {
    pub perception_id: Uuid,
    pub prediction_id: Uuid,
    pub relevance: f64,
    pub method: ComparisonMethod,
}

/// The comparison method — this IS the intelligence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ComparisonMethod {
    /// Simple cosine similarity between projected vectors.
    Cosine { projection_matrix: Vec<Vec<f64>> },
    /// Weighted Euclidean distance.
    WeightedEuclidean { weights: Vec<f64> },
    /// Attention-style: query from one DB, key/value from the other.
    CrossAttention {
        query_weights: Vec<Vec<f64>>,
        key_weights: Vec<Vec<f64>>,
    },
    /// K-nearest-neighbors lookup.
    KNN { k: usize },
}

/// The dual-database JEPA system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualDBJepa {
    pub perception_db: PerceptionDB,
    pub prediction_db: PredictionDB,
    pub comparison: ComparisonMethod,
    pub perception_dim: usize,
    pub prediction_dim: usize,
    pub learning_rate: f64,
    /// Average squared error from the latest `train_epoch`. Zero before training.
    #[serde(default)]
    pub last_avg_loss: f64,
    /// Number of completed `train_epoch` calls.
    #[serde(default)]
    pub epoch: usize,
}

/// Training record — a perception–prediction pair with known outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingPair {
    pub perception: PerceptionVector,
    pub prediction: PredictionVector,
    pub actual_outcome: f64,
    pub loss: f64,
}

/// The full JEPA training state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaTrainingState {
    pub pairs: Vec<TrainingPair>,
    pub total_loss: f64,
    pub avg_loss: f64,
    pub epoch: usize,
    pub converged: bool,
}

/// Query: "given this input, what should I predict?"
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForwardQuery {
    pub current_perception: PerceptionVector,
    pub top_k: usize,
}

/// Query: "what inputs preceded this kind of output?"
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReverseQuery {
    pub target_prediction: PredictionVector,
    pub top_k: usize,
}

// ---------------------------------------------------------------------------
// Vector maths (no external dependency)
// ---------------------------------------------------------------------------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn magnitude(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let ma = magnitude(a);
    let mb = magnitude(b);
    if ma < 1e-12 || mb < 1e-12 {
        return 0.0;
    }
    dot(a, b) / (ma * mb)
}

fn mat_vec_mul(mat: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    mat.iter().map(|row| dot(row, v)).collect()
}

fn try_mat_vec_mul(mat: &[Vec<f64>], v: &[f64], name: &str) -> Result<Vec<f64>, JepaError> {
    check_matrix(mat, mat.len(), v.len(), name)?;
    Ok(mat_vec_mul(mat, v))
}

/// Project a perception vector into prediction space using a projection matrix.
pub fn project_perception_to_prediction(perception: &[f64], matrix: &[Vec<f64>]) -> Vec<f64> {
    mat_vec_mul(matrix, perception)
}

/// Project a prediction vector into perception space using a projection matrix.
pub fn project_prediction_to_perception(prediction: &[f64], matrix: &[Vec<f64>]) -> Vec<f64> {
    mat_vec_mul(matrix, prediction)
}

// ---------------------------------------------------------------------------
// PerceptionDB
// ---------------------------------------------------------------------------

impl PerceptionDB {
    pub fn new(dim: usize) -> Self {
        Self {
            vectors: Vec::new(),
            dimension: dim,
            index: HashMap::new(),
        }
    }

    pub fn insert(&mut self, vec: PerceptionVector) {
        self.try_insert(vec)
            .expect("perception insert rejected the vector");
    }

    /// Insert a perception vector after checking dimension and finite values.
    /// A repeated id replaces the earlier vector.
    pub fn try_insert(&mut self, vec: PerceptionVector) -> Result<(), JepaError> {
        check_vector(&vec.vector, Some(self.dimension))?;
        if let Some(&idx) = self.index.get(&vec.id) {
            self.vectors[idx] = vec;
            return Ok(());
        }
        let idx = self.vectors.len();
        self.index.insert(vec.id, idx);
        self.vectors.push(vec);
        Ok(())
    }

    pub fn nearest(&self, query: &[f64], k: usize) -> Vec<&PerceptionVector> {
        self.try_nearest(query, k).unwrap_or_default()
    }

    pub fn try_nearest(
        &self,
        query: &[f64],
        k: usize,
    ) -> Result<Vec<&PerceptionVector>, JepaError> {
        check_vector(query, Some(self.dimension))?;
        let mut scored: Vec<(f64, &PerceptionVector)> = self
            .vectors
            .iter()
            .map(|v| (cosine_similarity(query, &v.vector), v))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored.into_iter().take(k).map(|(_, v)| v).collect())
    }

    pub fn get(&self, id: Uuid) -> Option<&PerceptionVector> {
        self.index.get(&id).and_then(|&i| self.vectors.get(i))
    }
}

// ---------------------------------------------------------------------------
// PredictionDB
// ---------------------------------------------------------------------------

impl PredictionDB {
    pub fn new(dim: usize) -> Self {
        Self {
            vectors: Vec::new(),
            dimension: dim,
            index: HashMap::new(),
        }
    }

    pub fn insert(&mut self, vec: PredictionVector) {
        self.try_insert(vec)
            .expect("prediction insert rejected the vector");
    }

    /// Insert a prediction vector after checking dimension and finite values.
    /// A repeated id replaces the earlier vector.
    pub fn try_insert(&mut self, vec: PredictionVector) -> Result<(), JepaError> {
        check_vector(&vec.vector, Some(self.dimension))?;
        if let Some(&idx) = self.index.get(&vec.id) {
            self.vectors[idx] = vec;
            return Ok(());
        }
        let idx = self.vectors.len();
        self.index.insert(vec.id, idx);
        self.vectors.push(vec);
        Ok(())
    }

    pub fn nearest(&self, query: &[f64], k: usize) -> Vec<&PredictionVector> {
        self.try_nearest(query, k).unwrap_or_default()
    }

    pub fn try_nearest(
        &self,
        query: &[f64],
        k: usize,
    ) -> Result<Vec<&PredictionVector>, JepaError> {
        check_vector(query, Some(self.dimension))?;
        let mut scored: Vec<(f64, &PredictionVector)> = self
            .vectors
            .iter()
            .map(|v| (cosine_similarity(query, &v.vector), v))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored.into_iter().take(k).map(|(_, v)| v).collect())
    }

    pub fn get(&self, id: Uuid) -> Option<&PredictionVector> {
        self.index.get(&id).and_then(|&i| self.vectors.get(i))
    }
}

// ---------------------------------------------------------------------------
// Helper constructors
// ---------------------------------------------------------------------------

impl PerceptionVector {
    /// Build a perception vector. The id is fresh. Room and tiles start empty.
    pub fn from_vector(vector: Vec<f64>) -> Result<Self, JepaError> {
        check_vector(&vector, None)?;
        Ok(Self {
            id: Uuid::new_v4(),
            vector,
            source_tiles: Vec::new(),
            room_id: String::new(),
            timestamp: 0,
        })
    }

    /// Build a perception vector tagged with a room id.
    pub fn in_room(room_id: impl Into<String>, vector: Vec<f64>) -> Result<Self, JepaError> {
        let mut perception = Self::from_vector(vector)?;
        perception.room_id = room_id.into();
        Ok(perception)
    }

    pub fn random(dim: usize) -> Self {
        Self::random_seeded(dim, next_seed())
    }

    pub fn random_seeded(dim: usize, seed: u64) -> Self {
        Self {
            id: Uuid::new_v4(),
            vector: random_components(dim, seed),
            source_tiles: Vec::new(),
            room_id: String::new(),
            timestamp: 0,
        }
    }

    pub fn with_vector(mut self, v: Vec<f64>) -> Self {
        self.vector = v;
        self
    }
}

impl PredictionVector {
    /// Build a prediction vector. Confidence starts at 1.
    pub fn from_vector(vector: Vec<f64>, predicted_value: f64) -> Result<Self, JepaError> {
        check_vector(&vector, None)?;
        if !predicted_value.is_finite() {
            return Err(JepaError::NonFinite);
        }
        Ok(Self {
            id: Uuid::new_v4(),
            vector,
            predicted_value,
            confidence: 1.0,
            room_id: String::new(),
            timestamp: 0,
        })
    }

    /// Build a prediction vector tagged with a room id.
    pub fn in_room(
        room_id: impl Into<String>,
        vector: Vec<f64>,
        predicted_value: f64,
        confidence: f64,
    ) -> Result<Self, JepaError> {
        if !confidence.is_finite() {
            return Err(JepaError::NonFinite);
        }
        let mut prediction = Self::from_vector(vector, predicted_value)?;
        prediction.room_id = room_id.into();
        prediction.confidence = confidence;
        Ok(prediction)
    }

    pub fn random(dim: usize) -> Self {
        Self::random_seeded(dim, next_seed())
    }

    pub fn random_seeded(dim: usize, seed: u64) -> Self {
        Self {
            id: Uuid::new_v4(),
            vector: random_components(dim, seed),
            predicted_value: 0.0,
            confidence: 1.0,
            room_id: String::new(),
            timestamp: 0,
        }
    }

    pub fn with_vector(mut self, v: Vec<f64>) -> Self {
        self.vector = v;
        self
    }
}

static RNG_COUNTER: AtomicU64 = AtomicU64::new(0x1234_5678_9ABC_DEF0);

fn next_seed() -> u64 {
    RNG_COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
}

/// xorshift64 components in [-1, 1]. A zero seed is replaced so the stream moves.
fn random_components(dim: usize, seed: u64) -> Vec<f64> {
    let mut state = if seed == 0 {
        0x1234_5678_9ABC_DEF0
    } else {
        seed
    };
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) * 2.0 - 1.0
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ComparisonMethod helpers
// ---------------------------------------------------------------------------

impl ComparisonMethod {
    /// Build a `Cosine` method with a random projection matrix (identity-ish).
    pub fn cosine_identity(perception_dim: usize, prediction_dim: usize) -> Self {
        let proj = if perception_dim <= prediction_dim {
            // pad with zeros
            (0..prediction_dim)
                .map(|i| {
                    (0..perception_dim)
                        .map(|j| if i == j { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect()
        } else {
            // truncate rows
            (0..prediction_dim)
                .map(|i| {
                    (0..perception_dim)
                        .map(|j| if i == j { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect()
        };
        Self::Cosine {
            projection_matrix: proj,
        }
    }

    pub fn weighted_euclidean_identity(dim: usize) -> Self {
        Self::WeightedEuclidean {
            weights: vec![1.0; dim],
        }
    }

    pub fn cross_attention_identity(perception_dim: usize, prediction_dim: usize) -> Self {
        let min_dim = perception_dim.min(prediction_dim);
        let qw = (0..min_dim)
            .map(|i| {
                (0..perception_dim)
                    .map(|j| if i == j { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let kw = (0..min_dim)
            .map(|i| {
                (0..prediction_dim)
                    .map(|j| if i == j { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        Self::CrossAttention {
            query_weights: qw,
            key_weights: kw,
        }
    }

    pub fn knn(k: usize) -> Self {
        Self::KNN { k }
    }
}

// ---------------------------------------------------------------------------
// DualDBJepa
// ---------------------------------------------------------------------------

impl DualDBJepa {
    pub fn new(perception_dim: usize, prediction_dim: usize, method: ComparisonMethod) -> Self {
        Self {
            perception_db: PerceptionDB::new(perception_dim),
            prediction_db: PredictionDB::new(prediction_dim),
            comparison: method,
            perception_dim,
            prediction_dim,
            learning_rate: 0.01,
            last_avg_loss: 0.0,
            epoch: 0,
        }
    }

    /// Open a model with cosine comparison and an identity projection.
    /// This is the plug-in constructor: dimensions are checked, and the
    /// default mapping copies the shared prefix of the two spaces.
    pub fn open(perception_dim: usize, prediction_dim: usize) -> Result<Self, JepaError> {
        if perception_dim == 0 || prediction_dim == 0 {
            return Err(JepaError::EmptyDimension);
        }
        Ok(Self::new(
            perception_dim,
            prediction_dim,
            ComparisonMethod::cosine_identity(perception_dim, prediction_dim),
        ))
    }

    /// Store one perception and the prediction that belongs with it.
    pub fn remember(
        &mut self,
        perception: PerceptionVector,
        prediction: PredictionVector,
    ) -> Result<(), JepaError> {
        // Check both first, so a refused prediction cannot leave half a pair.
        check_vector(&perception.vector, Some(self.perception_dim))?;
        check_vector(&prediction.vector, Some(self.prediction_dim))?;
        self.perception_db.try_insert(perception)?;
        self.prediction_db.try_insert(prediction)?;
        Ok(())
    }

    /// Given a perception, return the best stored predictions.
    pub fn predict(
        &self,
        perception: &PerceptionVector,
        top_k: usize,
    ) -> Result<Vec<CrossDBMatch>, JepaError> {
        check_vector(&perception.vector, Some(self.perception_dim))?;
        let query = ForwardQuery {
            current_perception: perception.clone(),
            top_k,
        };
        let mut scored = Vec::with_capacity(self.prediction_db.vectors.len());
        for pred in &self.prediction_db.vectors {
            let relevance = self.try_cross_compare(perception, pred)?;
            scored.push(CrossDBMatch {
                perception_id: query.current_perception.id,
                prediction_id: pred.id,
                relevance,
                method: self.comparison.clone(),
            });
        }
        scored.sort_by(|a, b| {
            b.relevance
                .partial_cmp(&a.relevance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        Ok(scored)
    }

    /// Given a prediction, return the perceptions that best explain it.
    pub fn recall(
        &self,
        prediction: &PredictionVector,
        top_k: usize,
    ) -> Result<Vec<CrossDBMatch>, JepaError> {
        check_vector(&prediction.vector, Some(self.prediction_dim))?;
        let mut scored = Vec::with_capacity(self.perception_db.vectors.len());
        for perc in &self.perception_db.vectors {
            let relevance = self.try_cross_compare(perc, prediction)?;
            scored.push(CrossDBMatch {
                perception_id: perc.id,
                prediction_id: prediction.id,
                relevance,
                method: self.comparison.clone(),
            });
        }
        scored.sort_by(|a, b| {
            b.relevance
                .partial_cmp(&a.relevance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        Ok(scored)
    }

    /// Write the model as JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), JepaError> {
        let text = self.to_json()?;
        fs::write(path, text).map_err(|err| JepaError::Io(err.to_string()))
    }

    /// Read a model previously written by [`Self::save_json`].
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, JepaError> {
        let text = fs::read_to_string(path).map_err(|err| JepaError::Io(err.to_string()))?;
        Self::from_json(&text)
    }

    pub fn to_json(&self) -> Result<String, JepaError> {
        serde_json::to_string_pretty(self).map_err(|err| JepaError::Json(err.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, JepaError> {
        let mut model: Self =
            serde_json::from_str(text).map_err(|err| JepaError::Json(err.to_string()))?;
        model.check_loaded()?;
        // The stored index is redundant. Rebuild it so a bad one cannot be trusted.
        let ids = model.perception_db.vectors.iter().map(|v| v.id);
        model.perception_db.index = ids.zip(0..).collect();
        let ids = model.prediction_db.vectors.iter().map(|v| v.id);
        model.prediction_db.index = ids.zip(0..).collect();
        Ok(model)
    }

    fn check_loaded(&self) -> Result<(), JepaError> {
        if self.perception_dim == 0 || self.prediction_dim == 0 {
            return Err(JepaError::EmptyDimension);
        }
        if self.perception_db.dimension != self.perception_dim
            || self.prediction_db.dimension != self.prediction_dim
        {
            return Err(JepaError::Shape(
                "database dimension does not match the model".into(),
            ));
        }
        for vector in &self.perception_db.vectors {
            check_vector(&vector.vector, Some(self.perception_dim))?;
        }
        for vector in &self.prediction_db.vectors {
            check_vector(&vector.vector, Some(self.prediction_dim))?;
        }
        self.check_method()
    }

    fn check_method(&self) -> Result<(), JepaError> {
        match &self.comparison {
            ComparisonMethod::Cosine { projection_matrix } => check_matrix(
                projection_matrix,
                self.prediction_dim,
                self.perception_dim,
                "projection_matrix",
            ),
            ComparisonMethod::WeightedEuclidean { weights } => {
                if self.perception_dim != self.prediction_dim {
                    return Err(JepaError::Shape(
                        "weighted euclidean needs equal perception and prediction dimensions"
                            .into(),
                    ));
                }
                check_vector(weights, Some(self.perception_dim))
            }
            ComparisonMethod::CrossAttention {
                query_weights,
                key_weights,
            } => {
                if query_weights.is_empty() || query_weights.len() != key_weights.len() {
                    return Err(JepaError::Shape(
                        "cross attention query and key row counts must match and be non-empty"
                            .into(),
                    ));
                }
                check_matrix(
                    query_weights,
                    query_weights.len(),
                    self.perception_dim,
                    "query_weights",
                )?;
                check_matrix(
                    key_weights,
                    key_weights.len(),
                    self.prediction_dim,
                    "key_weights",
                )
            }
            ComparisonMethod::KNN { k } => {
                if *k == 0 {
                    return Err(JepaError::Shape("knn k must be at least 1".into()));
                }
                if self.perception_dim != self.prediction_dim {
                    return Err(JepaError::Shape(
                        "knn needs equal perception and prediction dimensions".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Core cross-database comparison: relevance score between one perception
    /// and one prediction vector. A shape mismatch scores 0. Use
    /// [`Self::try_cross_compare`] to see the refusal.
    pub fn cross_compare(
        &self,
        perception: &PerceptionVector,
        prediction: &PredictionVector,
    ) -> f64 {
        self.try_cross_compare(perception, prediction)
            .unwrap_or(0.0)
    }

    /// Checked relevance score. Shape mismatches are errors.
    pub fn try_cross_compare(
        &self,
        perception: &PerceptionVector,
        prediction: &PredictionVector,
    ) -> Result<f64, JepaError> {
        check_vector(&perception.vector, Some(self.perception_dim))?;
        check_vector(&prediction.vector, Some(self.prediction_dim))?;
        self.check_method()?;
        match &self.comparison {
            ComparisonMethod::Cosine { projection_matrix } => {
                let projected =
                    try_mat_vec_mul(projection_matrix, &perception.vector, "projection_matrix")?;
                Ok(cosine_similarity(&projected, &prediction.vector))
            }
            ComparisonMethod::WeightedEuclidean { weights } => {
                let dist: f64 = (0..self.perception_dim)
                    .map(|i| weights[i] * (perception.vector[i] - prediction.vector[i]).powi(2))
                    .sum();
                Ok(1.0 / (1.0 + dist.sqrt()))
            }
            ComparisonMethod::CrossAttention {
                query_weights,
                key_weights,
            } => {
                let q = try_mat_vec_mul(query_weights, &perception.vector, "query_weights")?;
                let k = try_mat_vec_mul(key_weights, &prediction.vector, "key_weights")?;
                let scale = (q.len() as f64).sqrt();
                Ok(dot(&q, &k) / scale)
            }
            ComparisonMethod::KNN { .. } => {
                Ok(cosine_similarity(&perception.vector, &prediction.vector))
            }
        }
    }

    /// Full cross-comparison matrix between perception and prediction batches.
    pub fn batch_cross_compare(
        &self,
        perceptions: &[PerceptionVector],
        predictions: &[PredictionVector],
    ) -> Vec<Vec<f64>> {
        perceptions
            .iter()
            .map(|p| {
                predictions
                    .iter()
                    .map(|pr| self.cross_compare(p, pr))
                    .collect()
            })
            .collect()
    }

    /// Forward query: "given this perception, find the best matching predictions."
    pub fn forward_query(&self, query: &ForwardQuery) -> Vec<CrossDBMatch> {
        let mut scored: Vec<CrossDBMatch> = self
            .prediction_db
            .vectors
            .iter()
            .map(|pred| {
                let rel = self.cross_compare(&query.current_perception, pred);
                CrossDBMatch {
                    perception_id: query.current_perception.id,
                    prediction_id: pred.id,
                    relevance: rel,
                    method: self.comparison.clone(),
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.relevance
                .partial_cmp(&a.relevance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.into_iter().take(query.top_k).collect()
    }

    /// Reverse query: "given this desired prediction, find relevant perceptions."
    pub fn reverse_query(&self, query: &ReverseQuery) -> Vec<CrossDBMatch> {
        let mut scored: Vec<CrossDBMatch> = self
            .perception_db
            .vectors
            .iter()
            .map(|perc| {
                let rel = self.cross_compare(perc, &query.target_prediction);
                CrossDBMatch {
                    perception_id: perc.id,
                    prediction_id: query.target_prediction.id,
                    relevance: rel,
                    method: self.comparison.clone(),
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.relevance
                .partial_cmp(&a.relevance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.into_iter().take(query.top_k).collect()
    }

    /// Single training step — updates the comparison weights to reduce
    /// squared error between the relevance score and `actual_outcome`.
    /// A shape mismatch leaves the weights unchanged.
    pub fn train_step(&mut self, pair: TrainingPair) {
        let Ok(predicted_relevance) = self.try_cross_compare(&pair.perception, &pair.prediction)
        else {
            return;
        };
        if !pair.actual_outcome.is_finite() {
            return;
        }
        let error = predicted_relevance - pair.actual_outcome;
        let lr = self.learning_rate;
        let dloss_dscore = 2.0 * error;

        match &mut self.comparison {
            ComparisonMethod::Cosine { projection_matrix } => {
                let projected = mat_vec_mul(projection_matrix, &pair.perception.vector);
                let Some(grad_z) = cosine_grad(&projected, &pair.prediction.vector) else {
                    return;
                };
                for (i, row) in projection_matrix.iter_mut().enumerate() {
                    for (j, w) in row.iter_mut().enumerate() {
                        *w -= lr * dloss_dscore * grad_z[i] * pair.perception.vector[j];
                    }
                }
            }
            ComparisonMethod::WeightedEuclidean { weights } => {
                let mut sum = 0.0;
                for i in 0..weights.len() {
                    let diff = pair.perception.vector[i] - pair.prediction.vector[i];
                    sum += weights[i] * diff * diff;
                }
                let dist = sum.sqrt();
                if dist < 1e-12 {
                    return;
                }
                let dscore_ddist = -1.0 / (1.0 + dist).powi(2);
                for i in 0..weights.len() {
                    let diff = pair.perception.vector[i] - pair.prediction.vector[i];
                    let ddist_dw = (diff * diff) / (2.0 * dist);
                    weights[i] -= lr * dloss_dscore * dscore_ddist * ddist_dw;
                    weights[i] = weights[i].max(0.0);
                }
            }
            ComparisonMethod::CrossAttention {
                query_weights,
                key_weights,
            } => {
                let q = mat_vec_mul(query_weights, &pair.perception.vector);
                let k = mat_vec_mul(key_weights, &pair.prediction.vector);
                let scale = (q.len() as f64).sqrt();
                if scale < 1e-12 {
                    return;
                }
                for (i, row) in query_weights.iter_mut().enumerate() {
                    for (j, w) in row.iter_mut().enumerate() {
                        *w -= lr * dloss_dscore * (k[i] / scale) * pair.perception.vector[j];
                    }
                }
                for (i, row) in key_weights.iter_mut().enumerate() {
                    for (j, w) in row.iter_mut().enumerate() {
                        *w -= lr * dloss_dscore * (q[i] / scale) * pair.prediction.vector[j];
                    }
                }
            }
            ComparisonMethod::KNN { .. } => {
                // KNN has no trainable parameters — no-op
            }
        }
    }

    /// One training epoch over all pairs. Returns average loss.
    pub fn train_epoch(&mut self, pairs: &[TrainingPair]) -> f64 {
        let mut total_loss = 0.0;
        for pair in pairs {
            let predicted = self.cross_compare(&pair.perception, &pair.prediction);
            let loss = (predicted - pair.actual_outcome).powi(2);
            total_loss += loss;
            let mut p = pair.clone();
            p.loss = loss;
            self.train_step(p);
        }
        let avg = if pairs.is_empty() {
            0.0
        } else {
            total_loss / pairs.len() as f64
        };
        self.last_avg_loss = avg;
        self.epoch += 1;
        avg
    }

    /// Current training state snapshot.
    pub fn training_state(&self) -> JepaTrainingState {
        JepaTrainingState {
            pairs: Vec::new(),
            total_loss: self.last_avg_loss,
            avg_loss: self.last_avg_loss,
            epoch: self.epoch,
            converged: self.epoch > 0 && self.last_avg_loss <= 1e-6,
        }
    }

    /// True when at least one epoch has run and the latest average loss is
    /// at or below `threshold`.
    pub fn is_converged(&self, threshold: f64) -> bool {
        self.epoch > 0 && self.last_avg_loss <= threshold
    }
}

/// Gradient of cosine similarity with respect to the projected vector.
/// Returns None when either vector has near-zero length.
fn cosine_grad(projected: &[f64], target: &[f64]) -> Option<Vec<f64>> {
    let mag_z = magnitude(projected);
    let mag_y = magnitude(target);
    if mag_z < 1e-12 || mag_y < 1e-12 || projected.len() != target.len() {
        return None;
    }
    let score = dot(projected, target) / (mag_z * mag_y);
    let mut grad = vec![0.0; projected.len()];
    for i in 0..projected.len() {
        grad[i] = target[i] / (mag_z * mag_y) - score * projected[i] / (mag_z * mag_z);
    }
    Some(grad)
}

// ---------------------------------------------------------------------------
// Analysis functions
// ---------------------------------------------------------------------------

/// How different are the two spaces? Returns 0.0 (identical centroids) to 2.0
/// (opposite directions).
pub fn database_separation(perception_db: &PerceptionDB, prediction_db: &PredictionDB) -> f64 {
    if perception_db.vectors.is_empty() || prediction_db.vectors.is_empty() {
        return 0.0;
    }
    let p_centroid = centroid(
        &perception_db
            .vectors
            .iter()
            .map(|v| v.vector.clone())
            .collect::<Vec<_>>(),
    );
    let q_centroid = centroid(
        &prediction_db
            .vectors
            .iter()
            .map(|v| v.vector.clone())
            .collect::<Vec<_>>(),
    );
    let min_dim = p_centroid.len().min(q_centroid.len());
    let p: Vec<f64> = p_centroid[..min_dim].to_vec();
    let q: Vec<f64> = q_centroid[..min_dim].to_vec();
    1.0 - cosine_similarity(&p, &q)
}

/// How good is the cross-DB mapping? Returns avg relevance (higher = better).
pub fn mapping_quality(jepa: &DualDBJepa, test_pairs: &[TrainingPair]) -> f64 {
    if test_pairs.is_empty() {
        return 0.0;
    }
    let total: f64 = test_pairs
        .iter()
        .map(|p| {
            let predicted = jepa.cross_compare(&p.perception, &p.prediction);
            1.0 - (predicted - p.actual_outcome).abs()
        })
        .sum();
    (total / test_pairs.len() as f64).max(0.0)
}

/// Is one space richer than the other? Returns (perception_entropy - prediction_entropy).
/// Positive = perception space is richer.
pub fn information_asymmetry(perception_db: &PerceptionDB, prediction_db: &PredictionDB) -> f64 {
    let p_var = avg_variance(perception_db);
    let q_var = avg_variance(prediction_db);
    p_var - q_var
}

fn centroid(vecs: &[Vec<f64>]) -> Vec<f64> {
    if vecs.is_empty() {
        return Vec::new();
    }
    let dim = vecs.iter().map(|v| v.len()).min().unwrap_or(0);
    if dim == 0 {
        return Vec::new();
    }
    let n = vecs.len() as f64;
    (0..dim)
        .map(|j| vecs.iter().map(|v| v[j]).sum::<f64>() / n)
        .collect()
}

fn avg_variance<T>(db: &T) -> f64
where
    T: HasVectors,
{
    let vecs: Vec<&Vec<f64>> = db.vectors();
    if vecs.is_empty() {
        return 0.0;
    }
    let c = centroid(&vecs.iter().cloned().cloned().collect::<Vec<_>>());
    let n = vecs.len() as f64;
    let dim = c.len();
    if dim == 0 {
        return 0.0;
    }
    let total: f64 = vecs
        .iter()
        .map(|v| (0..dim).map(|j| (v[j] - c[j]).powi(2)).sum::<f64>())
        .sum();
    total / (n * dim as f64)
}

trait HasVectors {
    fn vectors(&self) -> Vec<&Vec<f64>>;
}

impl HasVectors for PerceptionDB {
    fn vectors(&self) -> Vec<&Vec<f64>> {
        self.vectors.iter().map(|v| &v.vector).collect()
    }
}

impl HasVectors for PredictionDB {
    fn vectors(&self) -> Vec<&Vec<f64>> {
        self.vectors.iter().map(|v| &v.vector).collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_perception(v: Vec<f64>) -> PerceptionVector {
        PerceptionVector {
            id: Uuid::new_v4(),
            vector: v,
            source_tiles: vec!["t1".into()],
            room_id: "r1".into(),
            timestamp: 0,
        }
    }

    fn make_prediction(v: Vec<f64>) -> PredictionVector {
        PredictionVector {
            id: Uuid::new_v4(),
            vector: v,
            predicted_value: 1.0,
            confidence: 1.0,
            room_id: "r1".into(),
            timestamp: 0,
        }
    }

    fn identity_proj(from: usize, to: usize) -> Vec<Vec<f64>> {
        (0..to)
            .map(|i| (0..from).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect()
    }

    // ---- PerceptionDB ----

    #[test]
    fn perception_db_insert_and_query() {
        let mut db = PerceptionDB::new(3);
        let p1 = make_perception(vec![1.0, 0.0, 0.0]);
        let p2 = make_perception(vec![0.0, 1.0, 0.0]);
        let p3 = make_perception(vec![0.9, 0.1, 0.0]);
        db.insert(p1.clone());
        db.insert(p2.clone());
        db.insert(p3.clone());
        let results = db.nearest(&[1.0, 0.0, 0.0], 2);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, p1.id);
    }

    #[test]
    fn perception_db_get_by_id() {
        let mut db = PerceptionDB::new(2);
        let p = make_perception(vec![1.0, 2.0]);
        let id = p.id;
        db.insert(p);
        assert_eq!(db.get(id).unwrap().vector, vec![1.0, 2.0]);
    }

    // ---- PredictionDB ----

    #[test]
    fn prediction_db_insert_and_query() {
        let mut db = PredictionDB::new(3);
        let q1 = make_prediction(vec![1.0, 0.0, 0.0]);
        let q2 = make_prediction(vec![0.0, 0.0, 1.0]);
        db.insert(q1.clone());
        db.insert(q2.clone());
        let results = db.nearest(&[0.0, 0.0, 1.0], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, q2.id);
    }

    #[test]
    fn prediction_db_get_by_id() {
        let mut db = PredictionDB::new(2);
        let q = make_prediction(vec![3.0, 4.0]);
        let id = q.id;
        db.insert(q);
        assert_eq!(db.get(id).unwrap().vector, vec![3.0, 4.0]);
    }

    // ---- Cross-database comparison: Cosine ----

    #[test]
    fn cross_compare_cosine_identical() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!((score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cross_compare_cosine_orthogonal() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![0.0, 1.0, 0.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!(score.abs() < 1e-9);
    }

    // ---- Cross-database comparison: Weighted Euclidean ----

    #[test]
    fn cross_compare_weighted_euclidean_identical() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::weighted_euclidean_identity(3));
        let p = make_perception(vec![1.0, 2.0, 3.0]);
        let q = make_prediction(vec![1.0, 2.0, 3.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!((score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cross_compare_weighted_euclidean_different() {
        let jepa = DualDBJepa::new(2, 2, ComparisonMethod::weighted_euclidean_identity(2));
        let p = make_perception(vec![0.0, 0.0]);
        let q = make_prediction(vec![1.0, 1.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!(score > 0.0 && score < 1.0);
    }

    // ---- Cross-database comparison: CrossAttention ----

    #[test]
    fn cross_compare_attention() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cross_attention_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!(score > 0.0);
    }

    // ---- Cross-database comparison: KNN ----

    #[test]
    fn cross_compare_knn() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::knn(3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!((score - 1.0).abs() < 1e-9);
    }

    // ---- Forward query ----

    #[test]
    fn forward_query_finds_best_match() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let q1 = make_prediction(vec![1.0, 0.0, 0.0]);
        let q2 = make_prediction(vec![0.0, 1.0, 0.0]);
        jepa.prediction_db.insert(q1.clone());
        jepa.prediction_db.insert(q2.clone());
        let p = make_perception(vec![0.9, 0.1, 0.0]);
        let query = ForwardQuery {
            current_perception: p,
            top_k: 1,
        };
        let results = jepa.forward_query(&query);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].prediction_id, q1.id);
    }

    // ---- Reverse query ----

    #[test]
    fn reverse_query_finds_best_match() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p1 = make_perception(vec![1.0, 0.0, 0.0]);
        let p2 = make_perception(vec![0.0, 1.0, 0.0]);
        jepa.perception_db.insert(p1.clone());
        jepa.perception_db.insert(p2.clone());
        let target = make_prediction(vec![0.9, 0.1, 0.0]);
        let query = ReverseQuery {
            target_prediction: target,
            top_k: 1,
        };
        let results = jepa.reverse_query(&query);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].perception_id, p1.id);
    }

    // ---- Projection ----

    #[test]
    fn projection_round_trip() {
        let v = vec![1.0, 2.0, 3.0];
        let forward = identity_proj(3, 2);
        let backward = identity_proj(2, 3);
        let projected = project_perception_to_prediction(&v, &forward);
        assert_eq!(projected, vec![1.0, 2.0]);
        let recovered = project_prediction_to_perception(&projected, &backward);
        assert_eq!(recovered, vec![1.0, 2.0, 0.0]);
    }

    #[test]
    fn projection_different_dims() {
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let proj = identity_proj(4, 2);
        let projected = project_perception_to_prediction(&v, &proj);
        assert_eq!(projected.len(), 2);
        assert_eq!(projected, vec![1.0, 2.0]);
    }

    // ---- Training ----

    #[test]
    fn train_step_updates_loss() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let pair = TrainingPair {
            perception: p,
            prediction: q,
            actual_outcome: 1.0,
            loss: 0.0,
        };
        let before = jepa.cross_compare(&pair.perception, &pair.prediction);
        jepa.train_step(pair.clone());
        // After a step with correct label, weights should stay close
        let after = jepa.cross_compare(&pair.perception, &pair.prediction);
        // They won't be identical since we nudged, but should be close
        assert!((before - after).abs() < 0.1);
    }

    #[test]
    fn train_epoch_converges() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![0.8, 0.2, 0.0]);
        let pairs: Vec<TrainingPair> = (0..50)
            .map(|_| TrainingPair {
                perception: p.clone(),
                prediction: q.clone(),
                actual_outcome: 0.9,
                loss: 0.0,
            })
            .collect();
        let first_loss = jepa.train_epoch(&pairs);
        let second_loss = jepa.train_epoch(&pairs);
        // Loss should decrease or stay same
        assert!(second_loss <= first_loss + 1e-6);
    }

    #[test]
    fn convergence_detection() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        assert!(!jepa.is_converged(1.0));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let pairs = vec![TrainingPair {
            perception: p,
            prediction: q,
            actual_outcome: 1.0,
            loss: 0.0,
        }];
        let loss = jepa.train_epoch(&pairs);
        assert!(loss < 1e-9);
        assert!(jepa.is_converged(1e-6));
        assert_eq!(jepa.training_state().epoch, 1);
    }

    // ---- Analysis ----

    #[test]
    fn database_separation_metric() {
        let mut pdb = PerceptionDB::new(3);
        let mut qdb = PredictionDB::new(3);
        pdb.insert(make_perception(vec![1.0, 0.0, 0.0]));
        pdb.insert(make_perception(vec![0.9, 0.1, 0.0]));
        qdb.insert(make_prediction(vec![0.0, 0.0, 1.0]));
        qdb.insert(make_prediction(vec![0.0, 0.1, 0.9]));
        let sep = database_separation(&pdb, &qdb);
        assert!(sep > 0.0 && sep <= 2.0);
    }

    #[test]
    fn mapping_quality_assessment() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        let pairs = vec![TrainingPair {
            perception: p,
            prediction: q,
            actual_outcome: 1.0,
            loss: 0.0,
        }];
        let quality = mapping_quality(&jepa, &pairs);
        assert!(quality > 0.5);
    }

    #[test]
    fn information_asymmetry_metric() {
        let mut pdb = PerceptionDB::new(2);
        let mut qdb = PredictionDB::new(2);
        // Richer perception space
        pdb.insert(make_perception(vec![1.0, 0.0]));
        pdb.insert(make_perception(vec![0.0, 1.0]));
        pdb.insert(make_perception(vec![-1.0, 0.0]));
        // Tighter prediction space
        qdb.insert(make_prediction(vec![0.1, 0.1]));
        qdb.insert(make_prediction(vec![0.11, 0.09]));
        let asym = information_asymmetry(&pdb, &qdb);
        assert!(asym > 0.0);
    }

    // ---- Batch cross-compare ----

    #[test]
    fn batch_cross_compare_matrix() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p1 = make_perception(vec![1.0, 0.0, 0.0]);
        let p2 = make_perception(vec![0.0, 1.0, 0.0]);
        let q1 = make_prediction(vec![1.0, 0.0, 0.0]);
        let q2 = make_prediction(vec![0.0, 1.0, 0.0]);
        let matrix = jepa.batch_cross_compare(&[p1, p2], &[q1, q2]);
        assert_eq!(matrix.len(), 2);
        assert_eq!(matrix[0].len(), 2);
        // p1-q1 should be ~1, p1-q2 ~0, p2-q1 ~0, p2-q2 ~1
        assert!((matrix[0][0] - 1.0).abs() < 1e-9);
        assert!(matrix[0][1].abs() < 1e-9);
        assert!(matrix[1][0].abs() < 1e-9);
        assert!((matrix[1][1] - 1.0).abs() < 1e-9);
    }

    // ---- Different dimensions ----

    #[test]
    fn different_dimensions_work() {
        let proj = identity_proj(16, 8);
        let jepa = DualDBJepa::new(
            16,
            8,
            ComparisonMethod::Cosine {
                projection_matrix: proj,
            },
        );
        let p = make_perception(vec![1.0; 16]);
        let q = make_prediction(vec![1.0; 8]);
        let score = jepa.cross_compare(&p, &q);
        assert!(score > 0.0);
    }

    // ---- Edge cases ----

    #[test]
    fn empty_dbs() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let query = ForwardQuery {
            current_perception: p,
            top_k: 5,
        };
        let results = jepa.forward_query(&query);
        assert!(results.is_empty());
    }

    #[test]
    fn single_entry() {
        let mut jepa = DualDBJepa::new(2, 2, ComparisonMethod::cosine_identity(2, 2));
        let q = make_prediction(vec![1.0, 0.0]);
        jepa.prediction_db.insert(q.clone());
        let p = make_perception(vec![1.0, 0.0]);
        let query = ForwardQuery {
            current_perception: p,
            top_k: 1,
        };
        let results = jepa.forward_query(&query);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].prediction_id, q.id);
    }

    #[test]
    fn identical_vectors() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let v = vec![1.0, 2.0, 3.0];
        let p = make_perception(v.clone());
        let q = make_prediction(v.clone());
        let score = jepa.cross_compare(&p, &q);
        assert!((score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn orthogonal_vectors() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![0.0, 1.0, 0.0]);
        let score = jepa.cross_compare(&p, &q);
        assert!(score.abs() < 1e-9);
    }

    // ---- Bidirectional consistency ----

    #[test]
    fn bidirectional_queries_consistent() {
        let mut jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        jepa.perception_db.insert(p.clone());
        jepa.prediction_db.insert(q.clone());

        let fwd = jepa.forward_query(&ForwardQuery {
            current_perception: p.clone(),
            top_k: 1,
        });
        let rev = jepa.reverse_query(&ReverseQuery {
            target_prediction: q.clone(),
            top_k: 1,
        });

        // Both should match with same relevance
        assert_eq!(fwd[0].relevance, rev[0].relevance);
    }

    #[test]
    fn training_state_snapshot() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        let state = jepa.training_state();
        assert!(state.pairs.is_empty());
        assert_eq!(state.epoch, 0);
    }

    #[test]
    fn database_separation_empty() {
        let pdb = PerceptionDB::new(3);
        let qdb = PredictionDB::new(3);
        assert_eq!(database_separation(&pdb, &qdb), 0.0);
    }

    #[test]
    fn mapping_quality_empty() {
        let jepa = DualDBJepa::new(3, 3, ComparisonMethod::cosine_identity(3, 3));
        assert_eq!(mapping_quality(&jepa, &[]), 0.0);
    }

    #[test]
    fn random_vectors_differ_and_stay_in_range() {
        let a = PerceptionVector::random_seeded(4, 7);
        let b = PerceptionVector::random_seeded(4, 8);
        assert_ne!(a.vector, b.vector);
        assert!(a.vector.iter().all(|x| (-1.0..=1.0).contains(x)));
        let c = PerceptionVector::random(4);
        let d = PerceptionVector::random(4);
        assert_ne!(c.vector, d.vector);
    }

    #[test]
    fn short_vector_is_rejected() {
        let mut db = PerceptionDB::new(3);
        let short = make_perception(vec![1.0, 0.0]);
        assert_eq!(
            db.try_insert(short),
            Err(JepaError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        );
        let jepa = DualDBJepa::open(3, 3).unwrap();
        let p = make_perception(vec![1.0, 0.0]);
        let q = make_prediction(vec![1.0, 0.0, 0.0]);
        assert!(jepa.try_cross_compare(&p, &q).is_err());
        assert_eq!(jepa.cross_compare(&p, &q), 0.0);
    }

    #[test]
    fn plug_in_remember_predict_and_reload() {
        let mut jepa = DualDBJepa::open(3, 3).unwrap();
        let seen = PerceptionVector::in_room("dock", vec![1.0, 0.0, 0.0]).unwrap();
        let action = PredictionVector::in_room("dock", vec![1.0, 0.0, 0.0], 1.0, 0.9).unwrap();
        let other = PredictionVector::in_room("dock", vec![0.0, 1.0, 0.0], 0.0, 0.4).unwrap();
        jepa.remember(seen.clone(), action.clone()).unwrap();
        jepa.prediction_db.try_insert(other).unwrap();
        let hits = jepa.predict(&seen, 1).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].prediction_id, action.id);
        assert!((hits[0].relevance - 1.0).abs() < 1e-9);

        let path = std::env::temp_dir().join("plato-jepa-dual-plug.json");
        jepa.save_json(&path).unwrap();
        let loaded = DualDBJepa::load_json(&path).unwrap();
        let again = loaded.predict(&seen, 1).unwrap();
        assert_eq!(again[0].prediction_id, action.id);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn cosine_training_moves_score_toward_target() {
        let mut jepa = DualDBJepa::open(3, 3).unwrap();
        jepa.learning_rate = 0.2;
        let p = make_perception(vec![1.0, 0.0, 0.0]);
        let q = make_prediction(vec![0.8, 0.2, 0.0]);
        let before = jepa.cross_compare(&p, &q);
        let target = 0.9;
        let start_err = (before - target).abs();
        for _ in 0..20 {
            jepa.train_step(TrainingPair {
                perception: p.clone(),
                prediction: q.clone(),
                actual_outcome: target,
                loss: 0.0,
            });
        }
        let after = jepa.cross_compare(&p, &q);
        assert!((after - target).abs() < start_err);
    }

    #[test]
    fn refused_pair_stores_nothing() {
        let mut jepa = DualDBJepa::open(2, 2).unwrap();
        let bad = make_prediction(vec![1.0, 0.0, 0.0]);
        assert!(jepa.remember(make_perception(vec![1.0, 0.0]), bad).is_err());
        assert!(jepa.perception_db.vectors.is_empty());
        assert!(jepa.prediction_db.vectors.is_empty());
    }

    #[test]
    fn load_rebuilds_a_wrong_index() {
        let mut jepa = DualDBJepa::open(2, 2).unwrap();
        let seen = make_perception(vec![1.0, 0.0]);
        let id = seen.id;
        jepa.remember(seen.clone(), make_prediction(vec![1.0, 0.0]))
            .unwrap();
        jepa.perception_db.index.insert(id, 99);
        let mut loaded = DualDBJepa::from_json(&jepa.to_json().unwrap()).unwrap();
        assert_eq!(loaded.perception_db.get(id).unwrap().id, id);
        loaded.perception_db.try_insert(seen).unwrap();
        assert_eq!(loaded.perception_db.vectors.len(), 1);
    }

    /// One small step must match the numeric slope of the squared error.
    #[test]
    fn training_step_follows_the_numeric_gradient() {
        fn weights(m: &mut ComparisonMethod) -> Vec<&mut f64> {
            match m {
                ComparisonMethod::Cosine { projection_matrix } => {
                    projection_matrix.iter_mut().flatten().collect()
                }
                ComparisonMethod::WeightedEuclidean { weights } => weights.iter_mut().collect(),
                ComparisonMethod::CrossAttention {
                    query_weights,
                    key_weights,
                } => query_weights
                    .iter_mut()
                    .chain(key_weights.iter_mut())
                    .flatten()
                    .collect(),
                ComparisonMethod::KNN { .. } => Vec::new(),
            }
        }
        let p = make_perception(vec![0.3, -0.7, 0.5]);
        let q = make_prediction(vec![0.9, 0.2, -0.4]);
        let target = 0.35;
        for method in [
            ComparisonMethod::cosine_identity(3, 3),
            ComparisonMethod::weighted_euclidean_identity(3),
            ComparisonMethod::cross_attention_identity(3, 3),
        ] {
            let mut jepa = DualDBJepa::new(3, 3, method);
            let loss = |j: &DualDBJepa| (j.cross_compare(&p, &q) - target).powi(2);
            let mut stepped = jepa.clone();
            stepped.train_step(TrainingPair {
                perception: p.clone(),
                prediction: q.clone(),
                actual_outcome: target,
                loss: 0.0,
            });
            let n = weights(&mut jepa.comparison).len();
            for i in 0..n {
                let start = *weights(&mut jepa.comparison)[i];
                let h = 1e-6;
                *weights(&mut jepa.comparison)[i] = start + h;
                let up = loss(&jepa);
                *weights(&mut jepa.comparison)[i] = start - h;
                let down = loss(&jepa);
                *weights(&mut jepa.comparison)[i] = start;
                let want = -jepa.learning_rate * (up - down) / (2.0 * h);
                let got = *weights(&mut stepped.comparison)[i] - start;
                assert!((got - want).abs() < 1e-9, "weight {i}: {got} vs {want}");
            }
        }
    }
}
