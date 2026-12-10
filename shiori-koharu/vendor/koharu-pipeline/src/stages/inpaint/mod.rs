//! Inpainting: each block's clean-up, the scan redrawn without its
//! lettering under its mask, and a painted area's new raster layer. The fill
//! tiers rebuild what they can; the inpainting model redraws the rest in
//! windows. LaMa's redraw is kept under the mask. An edit model redraws its
//! whole window, and the clean-up or raster keeps it all, shown through the
//! mask, as Photoshop keeps a Generative Fill result whole under its layer
//! mask, so painting or hiding the mask shows more of it.

mod align;
mod flat;
mod model;
mod read;
mod redraw;
pub(crate) mod shiori;
mod telea;
mod tone;
mod windows;
mod write;

use image::{GrayImage, RgbImage};
use indoc::indoc;
use koharu_scene::{LayerId, Rect, Tiles};
use serde::{Deserialize, Serialize};

pub use self::model::Inpainter;
use self::{
    flat::Fill,
    windows::{Region, Window},
};
use crate::Area;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[derive(specta::Type)]
pub struct InpainterConfig {
    /// What cleans pages and the Remove brush's areas.
    pub model: Inpainter,
    /// What Generative Fill's bar picks and keeps for the next fill, as
    /// Photoshop's Generative Fill keeps its own model; a fill brings the one
    /// its bar shows, in `model`'s place for its run.
    pub fill: Inpainter,
    /// What the model is asked when a run brings no prompt of its own, as an
    /// area's can; LaMa, which takes none, ignores it.
    pub prompt: String,
}

impl Default for InpainterConfig {
    fn default() -> Self {
        Self {
            model: Inpainter::default(),
            // A fill draws what its prompt asks, which LaMa, the clean-up's
            // default, can't.
            // [shiori] LaMa: the edit models are not here.
            fill: Inpainter::Lama,
            // An instruction, which Qwen-Image's edits read best. FLUX.3's
            // edits removed as much lettering with it as with a caption of the
            // result on seven page windows, and one sound effect less of seven
            // over busy art.
            prompt: indoc! {"
                Remove all the text, including dialogue, sound effects, and handwritten notes.
                Leave speech bubbles empty and keep everything else exactly the same."}
            .to_owned(),
        }
    }
}

/// A painted area to inpaint, its own prompt, and the layer its result goes
/// onto, or a new one's.
pub(crate) struct AreaWork {
    pub(crate) area: Area,
    pub(crate) prompt: Option<String>,
    pub(crate) layer: Option<LayerId>,
}

/// A page's scan as it's being filled, and what the model redraws in it.
struct Work {
    image: RgbImage,
    /// What the model redraws, with the letterings the run leaves, over the
    /// page.
    mask: GrayImage,
    regions: Vec<Region>,
    target: Target,
    /// Each window an edit model redrew, whole, as it drew it.
    windows: Vec<(Window, RgbImage)>,
}

enum Target {
    Blocks(Vec<Cleanup>),
    /// The area's rectangle and its mask over it.
    Area {
        rect: Rect,
        mask: GrayImage,
    },
}

/// A block's clean-up: its grown mask over `rect`, the clean-up's tiles now,
/// and whether the model redraws it.
struct Cleanup {
    block: LayerId,
    cleanup: LayerId,
    old: Tiles,
    rect: Rect,
    mask: GrayImage,
    /// The tier that filled it, or `None` when the model redraws any of it.
    fill: Option<Fill>,
    /// Its region, when the model redraws any of it.
    region: Option<usize>,
}

/// The page pixels `mask`, over `rect`, sets.
fn masked(rect: Rect, mask: &GrayImage) -> impl Iterator<Item = (u32, u32)> + '_ {
    let (x0, y0) = (rect.x as u32, rect.y as u32);
    mask.enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0[0] != 0)
        .map(move |(x, y, _)| (x0 + x, y0 + y))
}

/// Whether the page pixel at `x`, `y` is in `rect`.
fn inside(rect: Rect, x: u32, y: u32) -> bool {
    let (x, y) = (i64::from(x), i64::from(y));
    (i64::from(rect.x)..i64::from(rect.x) + i64::from(rect.width)).contains(&x)
        && (i64::from(rect.y)..i64::from(rect.y) + i64::from(rect.height)).contains(&y)
}
