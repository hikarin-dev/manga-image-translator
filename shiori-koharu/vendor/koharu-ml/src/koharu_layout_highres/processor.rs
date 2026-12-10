//! RF-DETR image preprocessing and instance segmentation postprocessing.
//!
//! https://github.com/roboflow/rf-detr/blob/4ab7c18729de9d02ffd0495795d0831b5630f01b/src/rfdetr/detr.py
//! https://github.com/roboflow/rf-detr/blob/4ab7c18729de9d02ffd0495795d0831b5630f01b/src/rfdetr/models/postprocess.py
//!
//! The checkpoint was trained on letterboxed pages instead of RF-DETR's
//! square resize: albumentations 2.0.8's `LongestMaxSize(resolution,
//! area_for_downscale="image")`, then `PadIfNeeded` to a square with the page
//! top-left on white (255), then RF-DETR's `Normalize`. Predictions map back
//! by one scale to a square of the page's long side, cropped to the page.
//!
//! [shiori] The pre- and post-processing on tensors run in Python
//! (`manga_translator/detection/koharu_layout_model.py`, a port of this
//! file); what is left here is the detection they hand over.

/// One query's detection, before `layout` relates them.
#[derive(Debug, Clone)]
pub struct Detection {
    pub label: String,
    pub score: f32,
    pub bbox: [f32; 4],
    pub mask: Mask,
}

#[derive(Debug, Clone)]
pub struct Mask {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Mask {
    #[must_use]
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let Some(local_x) = x.checked_sub(self.x) else {
            return false;
        };
        let Some(local_y) = y.checked_sub(self.y) else {
            return false;
        };
        if local_x >= self.width || local_y >= self.height {
            return false;
        }
        self.pixels
            .get(local_y as usize * self.width as usize + local_x as usize)
            .is_some_and(|value| *value != 0)
    }
}
