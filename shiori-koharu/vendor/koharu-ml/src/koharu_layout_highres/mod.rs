//! High-resolution manga layout: RF-DETR Seg 2XL instance segmentation of a
//! page's text, onomatopoeia, speech bubbles, and panels.
//!
//! Checkpoint:
//! https://huggingface.co/mayocream/koharu-layout-highres/tree/68077eb09401a46e548190ff2786bd405113ea8b
//! Upstream:
//! https://github.com/roboflow/rf-detr/tree/4ab7c18729de9d02ffd0495795d0831b5630f01b

mod layout;
mod measure;
mod order;
mod outlined;
mod processor;
mod rooms;
mod suppress;

use image::RgbImage;
use rayon::prelude::*;

pub use self::{
    layout::{Bubble, Kind, Layout, Lettering, Panel},
    measure::{Outline, Typography},
    processor::{Detection, Mask},
    rooms::{Split, split, straddles},
};

/// The lowest confidence an onomatopoeia detection keeps by default. The
/// checkpoint recommends 0.3, but on 212 pages of Blue Archive's comics about
/// two in five onomatopoeia scoring under 0.4 were drawn marks, such as anger
/// veins, sweat drops, and motion lines, or lettering a text detection
/// already covers.
pub const ONOMATOPOEIA_THRESHOLD: f32 = 0.4;

/// The lowest confidence a bubble detection keeps by default. The checkpoint
/// recommends 0.5, but on the same pages most bubbles scoring between 0.4 and
/// 0.5 were plain speech bubbles, and inpainting fills only a detected
/// bubble's text with its paper.
pub const BUBBLE_THRESHOLD: f32 = 0.4;

/// The network's detections on a page, before the work on the page's pixels
/// that turns them into its layout.
#[derive(Debug)]
pub struct Detected(Vec<Detection>);

impl Detected {
    /// [shiori] The detections the network's post-processing kept, as
    /// `KoharuLayoutHighres::inference` ends: one to an object.
    #[must_use]
    pub fn new(mut detections: Vec<Detection>) -> Self {
        suppress::suppress(&mut detections);
        Self(detections)
    }

    /// The layout on `page`, the image `inference` ran on: its text and
    /// onomatopoeia in reading order, its bubbles with the room each of
    /// their texts has, and its panels.
    #[must_use]
    pub fn layout(self, page: &RgbImage) -> Layout {
        let Self(mut detections) = self;
        // RF-DETR's lettering masks hug each stroke but miss counters and
        // parts of strokes, and its boxes can cut a line's glyphs. Each
        // lettering's are its own, so they're fitted in parallel.
        detections
            .par_iter_mut()
            .filter(|detection| matches!(detection.label.as_str(), "text" | "onomatopoeia"))
            .for_each(|detection| {
                (detection.mask, detection.bbox) =
                    measure::glyph_mask(&detection.mask, detection.bbox, page);
            });
        suppress::merge(&mut detections);
        suppress::disjoint(&mut detections);
        order::sort(&mut detections);
        layout::build(detections, page.width(), page.height())
    }
}
