//! Stands in for upstream's `koharu-runtime`, which installs libtorch and
//! CUDA and keeps its own download store. Of it the vendored crates use one
//! thing: a file of a Hugging Face repository at a pinned commit. Here the
//! server fetches it, by the function `set_resolver` is given, into its own
//! models folder with its own downloader.

use std::{path::PathBuf, sync::OnceLock};

use anyhow::{Result, anyhow};

/// What fetches a file of a repository, if it isn't there, and gives its path.
pub type Resolver = dyn Fn(&Repository, &str) -> Result<PathBuf> + Send + Sync;

static RESOLVER: OnceLock<Box<Resolver>> = OnceLock::new();

/// Sets what resolves every repository's files, once for the process; a
/// second call changes nothing.
pub fn set_resolver(resolver: Box<Resolver>) {
    let _ = RESOLVER.set(resolver);
}

/// Which of the Hub's kinds of repository one is.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Kind {
    Model,
    Dataset,
}

/// A Hugging Face model or dataset at a pinned commit.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Repository {
    pub kind: Kind,
    pub id: &'static str,
    pub commit: &'static str,
}

impl Repository {
    #[must_use]
    pub const fn model(id: &'static str, commit: &'static str) -> Self {
        Self::pinned(Kind::Model, id, commit)
    }

    #[must_use]
    pub const fn dataset(id: &'static str, commit: &'static str) -> Self {
        Self::pinned(Kind::Dataset, id, commit)
    }

    /// A repository is pinned only by a full commit hash, which a constant
    /// checks as it builds, as upstream's does.
    const fn pinned(kind: Kind, id: &'static str, commit: &'static str) -> Self {
        let hash = commit.as_bytes();
        assert!(hash.len() == 40, "a commit hash has 40 digits");
        let mut index = 0;
        while index < hash.len() {
            assert!(
                hash[index].is_ascii_hexdigit(),
                "a commit hash is hexadecimal"
            );
            index += 1;
        }
        Self { kind, id, commit }
    }

    /// The paths of the files `names` names, in the same order, each fetched
    /// first if it isn't there. Async as upstream's is; the fetch itself
    /// blocks the caller's thread.
    pub async fn resolve<const N: usize>(&self, names: [&str; N]) -> Result<[PathBuf; N]> {
        let resolver = RESOLVER
            .get()
            .ok_or_else(|| anyhow!("nothing resolves {}'s files yet", self.id))?;
        let mut paths = Vec::with_capacity(N);
        for name in names {
            paths.push(resolver(self, name)?);
        }
        Ok(paths.try_into().expect("a path a name"))
    }
}
