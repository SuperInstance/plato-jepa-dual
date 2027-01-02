# plato-jepa-dual

Dual-database JEPA: perception vectors and prediction vectors stay in separate stores. A comparison method scores how well one perception matches one prediction.

This crate is a library. The plug-in path is `open`, `remember`, `predict`, `save_json`, and `load_json`.

## Use it from another crate

From a checkout of this repository:

```toml
plato-jepa-dual = { path = "../plato-jepa-dual" }
```

After this tree is on GitHub:

```bash
cargo add plato-jepa-dual --git https://github.com/SuperInstance/plato-jepa-dual
```

```rust
use plato_jepa_dual::{DualDBJepa, PerceptionVector, PredictionVector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut jepa = DualDBJepa::open(3, 3)?;

    let seen = PerceptionVector::in_room("dock", vec![1.0, 0.0, 0.0])?;
    let go = PredictionVector::in_room("dock", vec![1.0, 0.0, 0.0], 1.0, 0.9)?;
    jepa.remember(seen, go)?;

    let query = PerceptionVector::in_room("dock", vec![0.9, 0.1, 0.0])?;
    let hits = jepa.predict(&query, 1)?;
    println!("relevance {:.3}", hits[0].relevance);

    jepa.save_json("jepa.json")?;
    let loaded = DualDBJepa::load_json("jepa.json")?;
    let again = loaded.predict(&query, 1)?;
    println!("reloaded relevance {:.3}", again[0].relevance);
    Ok(())
}
```

`open` builds a cosine model with an identity projection. Perception dimension and prediction dimension may differ. A vector whose length does not match the model is rejected.

## Run the example

```bash
git clone https://github.com/SuperInstance/plato-jepa-dual
cd plato-jepa-dual
cargo run --example remember_and_predict
cargo test
```

## What the calls do

| Call | Result |
|------|--------|
| `DualDBJepa::open(perception_dim, prediction_dim)` | Empty model, cosine comparison |
| `PerceptionVector::in_room(room, vector)` | Perception with a fresh id |
| `PredictionVector::in_room(room, vector, value, confidence)` | Prediction with a fresh id |
| `jepa.remember(perception, prediction)` | Store both vectors |
| `jepa.predict(&perception, k)` | Best `k` stored predictions |
| `jepa.recall(&prediction, k)` | Best `k` stored perceptions |
| `jepa.save_json(path)` / `DualDBJepa::load_json(path)` | Persist and restore the model |
| `jepa.train_epoch(&pairs)` | One pass that updates the comparison weights |

`ComparisonMethod` can also be weighted Euclidean distance, cross attention, or cosine nearest neighbors. Those constructors are `weighted_euclidean_identity`, `cross_attention_identity`, and `knn`. Pass the method to `DualDBJepa::new`.

`cross_compare` returns a relevance score. A shape mismatch scores `0`. `try_cross_compare` returns the error instead.

## Checks

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo run --example remember_and_predict
```

## License

MIT
