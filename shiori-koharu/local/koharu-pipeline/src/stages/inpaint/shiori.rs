//! [shiori] Inpainting for the server: `inpaint` with LaMa's network handed
//! in, which the server runs itself.

use anyhow::Result;
use koharu_ml::lama::Lama;
use koharu_scene::LayerId;
use serde_json::json;
use tokio_util::sync::CancellationToken;

pub use koharu_ml::lama::PadForward;

use super::{Target, flat::Fill, read, redraw, write};
use crate::{
    shiori::Page,
    stages::{Member, action},
};

/// What a page's clean-up took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cleaned {
    /// The blocks cleaned.
    pub blocks: usize,
    /// Those a fill tier rebuilt whole: in one colour, or smoothly.
    pub color: usize,
    pub smooth: usize,
    /// Those the network redrew any of.
    pub model: usize,
}

impl Page {
    /// Cleans the page's blocks, or of them only `only`, as a run on blocks
    /// does, which leaves the others' lettering on the scan: the fill tiers
    /// over the scan, then the network, `pad_forward`, on the windows they
    /// left, and each block's clean-up written. `prompt` is recorded as the
    /// settings' is; LaMa takes none.
    pub fn inpaint(
        &self,
        pad_forward: Box<PadForward>,
        prompt: &str,
        only: Option<Vec<LayerId>>,
    ) -> Result<Cleaned> {
        let member = Member {
            blocks: only.map(Into::into),
            ..self.member.clone()
        };
        let Some(work) = read::blocks(&member)? else {
            return Ok(Cleaned::default());
        };
        let mut cleaned = Cleaned::default();
        if let Target::Blocks(cleanups) = &work.target {
            cleaned.blocks = cleanups.len();
            for cleanup in cleanups {
                match cleanup.fill {
                    Some(Fill::Color) => cleaned.color += 1,
                    Some(Fill::Smooth) => cleaned.smooth += 1,
                    None => cleaned.model += 1,
                }
            }
        }
        let model = super::Inpainter::Lama;
        // What the fill tiers rebuilt all of needs no model.
        let work = match work.regions.is_empty() {
            true => work,
            false => redraw::windows(
                work,
                &Lama::new(pad_forward),
                prompt,
                true,
                &CancellationToken::new(),
            )?,
        };
        let parameters = (!prompt.trim().is_empty()).then(|| json!({"prompt": prompt}));
        let made = action("c2pa.created", &model.to_string(), parameters);
        let ops = {
            let session = self.member.session.lock();
            write::ops(&session, self.member.page, work, None, &made, "")?
        };
        self.apply("inpaint", ops)?;
        Ok(cleaned)
    }
}
