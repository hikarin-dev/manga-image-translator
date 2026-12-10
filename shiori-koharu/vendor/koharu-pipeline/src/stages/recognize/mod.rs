//! Recognition: each block's source wording, read from the scan inside its
//! source's frame, with the glyphs of the page's other blocks there blanked
//! in the crop's median colour: a frame can reach over a neighbour's
//! lettering, which would be read as this block's. One call reads every page
//! the task holds.

mod model;
pub(crate) mod shiori;

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use koharu_scene::{LayerId, Rect};
use serde::{Deserialize, Serialize};

pub use self::model::Recognizer;
use super::Member;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[derive(specta::Type)]
pub struct RecognizerConfig {
    pub model: Recognizer,
}

/// Each of the page's blocks the task works on, and the scan inside its
/// source's frame; `None` when there's none.
fn crops(member: &Member) -> anyhow::Result<Option<Vec<(LayerId, DynamicImage)>>> {
    let Some((project, scan)) = member.scan()? else {
        return Ok(None);
    };
    let (width, height) = (scan.width(), scan.height());
    let masks: Vec<(LayerId, Rect, GrayImage)> = {
        let session = member.session.lock();
        project
            .blocks(member.page)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(id, block)| {
                let tiles = session.tiles(block.mask.id, None).ok()?;
                let (rect, mask) = tiles.coverage(width, height)?;
                Some((id, rect, mask))
            })
            .collect()
    };
    let crops: Vec<(LayerId, DynamicImage)> = member
        .blocks(&project)
        .into_iter()
        .filter_map(|(id, block)| {
            let rect = Rect::covering(block.source.bounds()?, width, height)?;
            let mut crop = scan
                .crop_imm(rect.x as u32, rect.y as u32, rect.width, rect.height)
                .to_rgb8();
            blank(&mut crop, rect, id, &masks);
            Some((id, DynamicImage::ImageRgb8(crop)))
        })
        .collect();
    Ok((!crops.is_empty()).then_some(crops))
}

/// Blanks in `crop`, the scan over `rect`, the pixels of the other blocks'
/// `masks` that block `own`'s mask doesn't hold, in the crop's median colour.
fn blank(crop: &mut RgbImage, rect: Rect, own: LayerId, masks: &[(LayerId, Rect, GrayImage)]) {
    // Each channel's middle value, the one a sort would put at `len / 2`:
    // count the pixels of each value, then add the counts up from 0 until they
    // pass the middle. An empty crop has none, and gets white.
    let middle = crop.pixels().len() / 2;
    let median: [u8; 3] = std::array::from_fn(|channel| {
        let mut counts = [0; 256];
        for pixel in crop.pixels() {
            counts[usize::from(pixel[channel])] += 1;
        }
        let mut seen = 0;
        for (value, count) in counts.into_iter().enumerate() {
            seen += count;
            if seen > middle {
                return value as u8;
            }
        }
        u8::MAX
    });
    // The crop's pixels the other blocks' masks hold, and those `own`'s do.
    // Each mask is read only where it lies over the crop.
    let (width, height) = crop.dimensions();
    let mut others = GrayImage::new(width, height);
    let mut mine = GrayImage::new(width, height);
    for (id, at, mask) in masks {
        let held = if *id == own { &mut mine } else { &mut others };
        let (left, top) = (at.x - rect.x, at.y - rect.y);
        let columns = left.max(0)..(left + mask.width() as i32).min(width as i32);
        let rows = top.max(0)..(top + mask.height() as i32).min(height as i32);
        for y in rows {
            for x in columns.clone() {
                if mask.get_pixel((x - left) as u32, (y - top) as u32)[0] != 0 {
                    held.put_pixel(x as u32, y as u32, Luma([u8::MAX]));
                }
            }
        }
    }
    for (x, y, pixel) in crop.enumerate_pixels_mut() {
        if others.get_pixel(x, y)[0] != 0 && mine.get_pixel(x, y)[0] == 0 {
            *pixel = Rgb(median);
        }
    }
}
