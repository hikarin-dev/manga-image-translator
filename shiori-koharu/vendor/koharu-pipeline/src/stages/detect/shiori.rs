//! [shiori] Detection for the server: `detect` as it runs after the layout
//! network, and before and after the font network, both of which the server
//! runs itself.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use image::RgbImage;
use koharu_ml::koharu_layout_highres::{Detected, Detection, Layout, Typography};
use koharu_ml::yuzumarker_font_detection::Kernel;
use rayon::prelude::*;

use super::{DetectorConfig, layers, ops};
use crate::shiori::Page;

/// What the layout network found on a page, laid out and measured, before
/// its blocks are written.
pub struct Found {
    layout: Layout,
    typography: Vec<Option<Typography>>,
    masks: Vec<Option<layers::Grown>>,
    /// Each crop the font network reads, and the lettering it's of.
    crops: Vec<(usize, RgbImage)>,
}

impl Found {
    /// The crops whose font is read, in the order their readings come back;
    /// none unless the settings ask for styles.
    pub fn crops(&self) -> impl ExactSizeIterator<Item = &RgbImage> {
        self.crops.iter().map(|(_, crop)| crop)
    }

    pub fn letterings(&self) -> usize {
        self.layout.lettering.len()
    }

    /// Each lettering's font reading: its crops' `readings`, in the crops'
    /// order, averaged; `None` for a lettering no crop was read of.
    pub fn read(&self, readings: Vec<BTreeMap<Kernel, f32>>) -> Result<Vec<Option<layers::Kernels>>> {
        ensure!(
            readings.len() == self.crops.len(),
            "{} readings for {} crops",
            readings.len(),
            self.crops.len()
        );
        let mut sums: Vec<Option<(layers::Kernels, f32)>> = vec![None; self.layout.lettering.len()];
        for ((at, _), read) in self.crops.iter().zip(readings) {
            let (sum, count) = sums[*at].get_or_insert_with(Default::default);
            for (kernel, probability) in read {
                *sum.entry(kernel).or_default() += probability;
            }
            *count += 1.0;
        }
        Ok(sums
            .into_iter()
            .map(|sum| {
                sum.map(|(sum, count)| {
                    sum.into_iter()
                        .map(|(kernel, total)| (kernel, total / count))
                        .collect()
                })
            })
            .collect())
    }
}

impl Page {
    /// The first half of `detect`, after the layout network: its
    /// `detections`, those its post-processing kept, laid out on the scan,
    /// each lettering measured, masked, and cropped for the font network.
    pub fn found(&self, detections: Vec<Detection>, config: &DetectorConfig) -> Result<Option<Found>> {
        let Some((_, scan)) = self.member.scan()? else {
            return Ok(None);
        };
        let pixels = scan.to_rgb8();
        let layout = Detected::new(detections).layout(&pixels);
        let typography: Vec<Option<Typography>> = layout
            .lettering
            .par_iter()
            .map(|lettering| lettering.typography(&pixels))
            .collect();
        let masks = layers::masks(&layout, &typography, config.dilation);
        let crops = match config.style {
            true => layers::crops(&layout, &pixels),
            false => Vec::new(),
        };
        Ok(Some(Found {
            layout,
            typography,
            masks,
            crops,
        }))
    }

    /// The second half: the page's panels, balloons, and blocks written in
    /// place of the ones there, each lettering with its font reading in
    /// `kernels`, as `Found::read` gives them or as an earlier run's did.
    /// `model` names the detector.
    pub fn detected(
        &self,
        found: Found,
        kernels: Vec<Option<layers::Kernels>>,
        model: &str,
    ) -> Result<()> {
        let Found {
            layout,
            typography,
            masks,
            ..
        } = found;
        ensure!(
            kernels.len() == layout.lettering.len(),
            "{} font readings for {} letterings",
            kernels.len(),
            layout.lettering.len()
        );
        let project = self.member.session.lock().project();
        let ops = ops(
            &project,
            self.member.page,
            &layout,
            &typography,
            &kernels,
            masks,
            model,
        )?;
        self.apply("detect", ops)
    }
}
