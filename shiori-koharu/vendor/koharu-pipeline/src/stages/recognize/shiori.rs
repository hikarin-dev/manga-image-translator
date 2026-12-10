//! [shiori] Recognition for the server: `recognize` before and after the
//! OCR network, which the server runs itself, on several pages' crops at once.

use anyhow::Result;
use image::RgbImage;
use koharu_scene::{LayerId, Op};
use serde_json::json;

use super::crops;
use crate::{
    shiori::Page,
    stages::{action, writable},
};

/// A block's source as the OCR network reads it.
pub struct Crop {
    pub block: LayerId,
    pub image: RgbImage,
}

impl Page {
    /// Each block's crop of the scan, its neighbours' glyphs blanked, in
    /// reading order.
    pub fn crops(&self) -> Result<Vec<Crop>> {
        Ok(crops(&self.member)?
            .unwrap_or_default()
            .into_iter()
            .map(|(block, image)| Crop {
                block,
                image: image.into_rgb8(),
            })
            .collect())
    }

    /// Writes each block's `texts`, read by `model` in `language`, a BCP 47
    /// tag, `und` for a model that reads several and doesn't say which.
    pub fn recognized(
        &self,
        texts: Vec<(LayerId, String)>,
        language: &str,
        model: &str,
    ) -> Result<()> {
        let project = self.member.session.lock().project();
        let mut ops = Vec::new();
        for (block, text) in texts {
            if writable(&project, block).is_none() {
                continue;
            }
            ops.push(Op::UpdateLayer {
                layer: block.into(),
                patch: json!({"source": {"content": text, "language": language}}),
            });
            ops.push(Op::SetAttribute {
                layer: block.into(),
                namespace: "c2pa".to_owned(),
                key: "ocr".to_owned(),
                value: Some(action("c2pa.created", model, None)),
            });
        }
        self.apply("recognize", ops)
    }
}
