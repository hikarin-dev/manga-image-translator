//! LaMa inpainting, run as IOPaint runs it: Big-LaMa's FFC ResNet generator,
//! fine-tuned on manga, given the masked regions of a page.
//!
//! Upstream:
//! https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/model/base.py

// [shiori] The network runs in the server's Python, which is handed in as
// `PadForward`: `config`, `model` and the weights' repository are not vendored.
mod processor;

use anyhow::{Result, ensure};
use image::{DynamicImage, GrayImage, RgbImage};

/// The longest side LaMa redraws whole; a larger image goes a crop around
/// each masked region at a time, as IOPaint's `InpaintModel` does.
pub const WHOLE: u32 = 800;

/// [shiori] IOPaint's `_pad_forward` on an image and its mask of one size: the
/// two padded to a multiple of 8, through the network, cropped back, and
/// blended over the image by the mask.
pub type PadForward = dyn Fn(&RgbImage, &GrayImage) -> Result<RgbImage> + Send + Sync;

pub struct Lama {
    pad_forward: Box<PadForward>,
}

impl Lama {
    /// [shiori] LaMa around a network that runs elsewhere.
    pub fn new(pad_forward: Box<PadForward>) -> Self {
        Self { pad_forward }
    }

    /// `image` repainted where `mask` is white, IOPaint's
    /// `InpaintModel.__call__` at its defaults: a page over 800 pixels on its
    /// long side goes a crop at a time, with a margin of 128 around each masked
    /// region.
    /// https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/schema.py#L206-L214
    pub fn inference(&self, image: &DynamicImage, mask: &GrayImage) -> Result<RgbImage> {
        let image = image.to_rgb8();
        ensure!(
            image.dimensions() == mask.dimensions(),
            "image and mask dimensions differ: image={:?}, mask={:?}",
            image.dimensions(),
            mask.dimensions()
        );
        ensure!(
            image.width() > 0 && image.height() > 0,
            "image dimensions must be non-zero"
        );
        if image.width().max(image.height()) <= WHOLE {
            return self.pad_forward(&image, mask);
        }

        let boxes = processor::boxes_from_mask(mask);
        let mut crop_results = Vec::with_capacity(boxes.len());
        for bounding_box in boxes {
            let crop_box =
                processor::crop_box(image.width(), image.height(), bounding_box, 128);
            let [left, top, right, bottom] = crop_box;
            let crop_image =
                image::imageops::crop_imm(&image, left, top, right - left, bottom - top)
                    .to_image();
            let crop_mask =
                image::imageops::crop_imm(mask, left, top, right - left, bottom - top)
                    .to_image();
            crop_results.push((self.pad_forward(&crop_image, &crop_mask)?, crop_box));
        }

        let mut result = image;
        for (crop_result, [left, top, _, _]) in crop_results {
            image::imageops::replace(&mut result, &crop_result, left.into(), top.into());
        }
        Ok(result)
    }

    fn pad_forward(&self, image: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        (self.pad_forward)(image, mask)
    }
}
