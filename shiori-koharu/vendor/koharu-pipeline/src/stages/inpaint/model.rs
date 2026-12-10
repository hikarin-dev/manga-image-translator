//! The inpainters, and how each redraws a window: LaMa under the mask, the
//! edit models all of it. Each returns what it drew; the redraw fits it back
//! to the window the same way for all of them.

use image::{DynamicImage, GrayImage, RgbImage};
use koharu_ml::lama::{self, Lama};
use serde::{Deserialize, Serialize};
use strum::{Display, VariantArray};

/// The inpainters, by id in the section and by name.
#[derive(
    Clone, Copy, Debug, Default, Display, Eq, Hash, PartialEq, Serialize, Deserialize, VariantArray,
)]
#[serde(rename_all = "kebab-case")]
#[derive(specta::Type)]
pub enum Inpainter {
    #[default]
    #[strum(to_string = "LaMa")]
    Lama,
}

pub(super) trait Inpaint {
    /// `image` redrawn where `mask` is set, after `prompt`, which may be
    /// blank, as the model drew it: an edit model on its own grid, and all of
    /// it.
    fn inference(
        &self,
        image: &RgbImage,
        mask: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage>;

    /// Whether it's a generative edit model, which redraws the whole image
    /// rather than only the mask, so all of what it drew is worth keeping.
    fn generative(&self) -> bool {
        false
    }

    /// The longest side of a window it redraws in one pass.
    fn pass(&self) -> u32 {
        u32::MAX
    }
}

impl Inpaint for Lama {
    fn inference(
        &self,
        image: &RgbImage,
        mask: &GrayImage,
        // It takes no prompt.
        _: &str,
    ) -> anyhow::Result<RgbImage> {
        Lama::inference(self, &DynamicImage::ImageRgb8(image.clone()), mask)
    }

    /// Past it LaMa crops around each masked region and runs once for each.
    fn pass(&self) -> u32 {
        lama::WHOLE
    }
}
