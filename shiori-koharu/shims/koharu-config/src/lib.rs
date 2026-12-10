//! Stands in for upstream's `koharu-config`, which reads and writes
//! `~/.koharu/config.toml`. The server keeps its own settings and passes them
//! in, so only the trait the vendored crates' sections implement is here.

use serde::{Serialize, de::DeserializeOwned};

/// A table of upstream's `config.toml`.
pub trait Section: Serialize + DeserializeOwned {
    /// The table's name, such as `pipeline`.
    const NAME: &'static str;
}
