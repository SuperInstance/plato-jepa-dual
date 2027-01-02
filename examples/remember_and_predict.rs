//! Store one perception with its prediction, ask for the best match, then
//! reload the model from JSON.

use plato_jepa_dual::{DualDBJepa, PerceptionVector, PredictionVector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut jepa = DualDBJepa::open(3, 3)?;

    let seen = PerceptionVector::in_room("dock", vec![1.0, 0.0, 0.0])?;
    let go = PredictionVector::in_room("dock", vec![1.0, 0.0, 0.0], 1.0, 0.9)?;
    let wait = PredictionVector::in_room("dock", vec![0.0, 1.0, 0.0], 0.0, 0.4)?;
    let seen_id = seen.id;
    let go_id = go.id;

    jepa.remember(seen, go)?;
    jepa.prediction_db
        .try_insert(wait)
        .map_err(|err| err.to_string())?;

    let query = PerceptionVector::in_room("dock", vec![0.9, 0.1, 0.0])?;
    let hits = jepa.predict(&query, 1)?;
    println!(
        "best prediction {} relevance {:.3}",
        hits[0].prediction_id, hits[0].relevance
    );
    assert_eq!(hits[0].prediction_id, go_id);

    let path = std::env::temp_dir().join("plato-jepa-dual-example.json");
    jepa.save_json(&path)?;
    let loaded = DualDBJepa::load_json(&path)?;
    let again = loaded.predict(&query, 1)?;
    println!(
        "reloaded prediction {} relevance {:.3}",
        again[0].prediction_id, again[0].relevance
    );
    assert_eq!(again[0].prediction_id, go_id);
    let _ = seen_id;
    let _ = std::fs::remove_file(path);
    Ok(())
}
