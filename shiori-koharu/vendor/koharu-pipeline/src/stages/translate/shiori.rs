//! [shiori] Translation for the server: `translate` before and after the
//! translator, which is the server's own, with its own batches and prompts.
//! What is upstream's here is which texts go to it, and how each translation
//! is placed and written.

use anyhow::Result;
use koharu_scene::{Direction, LanguageIdentifier, LayerId, Role};

use super::{Translated, TranslatorConfig, placed, written};
use crate::shiori::Page;

/// A block's source wording for the translator.
pub struct Source {
    pub block: LayerId,
    pub text: String,
    pub language: LanguageIdentifier,
    /// Whether it's a sound effect.
    pub sfx: bool,
    /// Where the original lettering lies on the page.
    pub bounds: Option<kurbo::Rect>,
    /// Its size as detection measured it, in pixels.
    pub size: Option<f64>,
    pub vertical: bool,
}

impl Page {
    /// The page's texts to translate, in reading order: each block's source
    /// that isn't blank, as `page` gathers them.
    pub fn sources(&self) -> Vec<Source> {
        let mut sources = self.blocks();
        sources.retain(|source| !source.text.trim().is_empty());
        sources
    }

    /// Every block's source in reading order, read or not: where detection
    /// found each, before OCR.
    pub fn blocks(&self) -> Vec<Source> {
        let project = self.member.session.lock().project();
        self.member
            .blocks(&project)
            .into_iter()
            .map(|(block, found)| Source {
                block,
                text: found.source.content.text(),
                language: found.source.language.clone(),
                sfx: found.role == Role::Sfx,
                bounds: found.source.bounds(),
                size: found.source.style.chars.size,
                vertical: found.source.direction == Direction::Vertical,
            })
            .collect()
    }

    /// Places and writes `translations`, each block's new wording, as
    /// `translate` does once its model answered. `config` gives the target
    /// language, and names the translator.
    pub fn translated(
        &self,
        translations: Vec<(LayerId, String)>,
        config: &TranslatorConfig,
    ) -> Result<()> {
        let project = self.member.session.lock().project();
        let translated = translations
            .into_iter()
            .filter_map(|(block, text)| {
                let source = project.layer(block).ok().and_then(|layer| match &layer.content {
                    koharu_scene::Content::Block(found) => Some(found.source.language.clone()),
                    _ => None,
                })?;
                Some(Translated {
                    block,
                    source,
                    text,
                    placed: None,
                })
            })
            .collect();
        // Placing measures the texts, which waits for a font that isn't in
        // yet, so it's done before the project is held to write them.
        let translated = placed(&project, self.member.page, translated, &config.target)?;
        let ops = written(&self.member.session.lock().project(), translated, config);
        self.apply("translate", ops)
    }
}
