use serde::{Deserialize, Serialize};
use strum::{Display, VariantArray};

/// The recognizers, by id in the section and by name.
#[derive(
    Clone, Copy, Debug, Default, Display, Eq, Hash, PartialEq, Serialize, Deserialize, VariantArray,
)]
#[serde(rename_all = "kebab-case")]
#[derive(specta::Type)]
pub enum Recognizer {
    #[strum(to_string = "Manga OCR AR")]
    MangaOcrAr,
    #[strum(to_string = "Baberu OCR")]
    BaberuOcr,
    #[default]
    #[strum(to_string = "Hayai OCR")]
    HayaiOcr,
}
