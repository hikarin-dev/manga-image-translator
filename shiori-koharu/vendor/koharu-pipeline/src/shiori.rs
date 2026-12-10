//! [shiori] How the translation server reaches the stages: not upstream's.
//!
//! Upstream's pipeline runs its stages itself, a project's pages one after
//! another, with its models on a GPU thread of its own. The server has its
//! own order of work (pages in flight together, batches across pages, its
//! networks in Python), so here a stage is a function the server calls for a
//! page, and each stage's `shiori` module, inside the stage, runs upstream's
//! own code for it: nothing of a stage's is made public for it by patch.
//!
//! A `Book` is one job's pages in a project in memory. The pages are in one
//! project, as a book's are upstream, because placement letters a page by its
//! book's readings: its dialogue's face and weight are the book's.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use image::RgbaImage;
use koharu_renderer::{Renderer, RendererConfig, ResolvedText};
use koharu_scene::{Edit, Frame, Hash, LayerId, Meta, Op, Session, Text};
use kurbo::{BezPath, PathEl, Shape as _};
use parking_lot::Mutex;
use petgraph::stable_graph::NodeIndex;
use tokio_util::sync::CancellationToken;

pub use crate::stages::{
    detect::shiori::Found,
    inpaint::shiori::{Cleaned, PadForward},
    recognize::shiori::Crop,
    translate::shiori::Source,
};
use crate::{RunId, stages::Member};

/// A job's pages, in a project of their own that no file holds.
#[derive(Clone)]
pub struct Book {
    session: Arc<Mutex<Session>>,
}

impl Book {
    /// An empty book, with upstream's default faces for each style.
    pub fn new() -> Result<Self> {
        let meta: Meta = serde_json::from_value(serde_json::to_value(RendererConfig::default())?)?;
        Ok(Self {
            session: Arc::new(Mutex::new(Session::in_memory(meta)?)),
        })
    }

    /// A new last page whose scan is `scan`, an encoded image.
    pub fn add(&self, scan: Vec<u8>) -> Result<Page> {
        let mut session = self.session.lock();
        let index = session.project().pages().count();
        let background = Some(Hash::of(&scan));
        let change = session.apply(Edit {
            label: "page".to_owned(),
            ops: vec![
                Op::AddFile { bytes: scan },
                Op::AddPage {
                    id: None,
                    index,
                    size: None,
                    background,
                    region: None,
                    name: None,
                },
            ],
        })?;
        let page = *change.pages.added.first().context("the page added")?;
        Ok(Page {
            member: Member {
                run: RunId(0),
                job: NodeIndex::new(0),
                page,
                index,
                blocks: None,
                session: Arc::clone(&self.session),
                cancel: CancellationToken::new(),
                started: Arc::default(),
            },
        })
    }
}

/// A page of a book. Each stage adds its own functions, in its `shiori`.
pub struct Page {
    pub(crate) member: Member,
}

impl Page {
    /// Applies `ops` to the page's project as one step named `label`, as
    /// `Member::apply` does on upstream's blocking threads.
    pub(crate) fn apply(&self, label: &str, ops: Vec<Op>) -> Result<()> {
        if !ops.is_empty() {
            self.member.session.lock().apply(Edit {
                label: label.to_owned(),
                ops,
            })?;
        }
        Ok(())
    }

    /// The page's size, its scan's.
    pub fn size(&self) -> Result<(u32, u32)> {
        let project = self.member.session.lock().project();
        let size = project.page(self.member.page)?.size;
        Ok((size.width, size.height))
    }

    /// The page as the project holds it now: its layers, with each block's
    /// source, translation and attributes.
    pub fn scene(&self) -> Result<serde_json::Value> {
        let project = self.member.session.lock().project();
        Ok(serde_json::to_value(project.page(self.member.page)?)?)
    }

    /// The page drawn: its scan, each block's clean-up, and its translations,
    /// with what each translation's layout resolved to; and, when `cleaned`,
    /// the same page without its lettering. The render keeps nothing for a
    /// next one, as upstream's export doesn't.
    pub fn render(&self, cleaned: bool) -> Result<Drawn> {
        let (frame, blocks) = {
            let session = self.member.session.lock();
            let project = session.project();
            let blocks: Vec<(LayerId, Vec<(f64, f64)>)> = self
                .member
                .blocks(&project)
                .into_iter()
                .map(|(block, found)| (block, found.translation.as_ref().map_or_else(Vec::new, room)))
                .collect();
            let frame = Renderer::get()
                .passing()
                .render(&session, self.member.page)?;
            (frame, blocks)
        };
        let texts = blocks
            .into_iter()
            .filter_map(|(block, room)| {
                let drawn = frame.translation(block)?;
                Some(Lettered {
                    block,
                    bounds: drawn.bounds()?,
                    room,
                    text: drawn.text()?.clone(),
                })
            })
            .collect();
        Ok(Drawn {
            image: frame.rasterize()?.image,
            cleaned: match cleaned {
                true => Some(frame.unlettered().rasterize()?.image),
                false => None,
            },
            texts,
        })
    }
}

/// A page drawn.
pub struct Drawn {
    pub image: RgbaImage,
    /// The page without its lettering, when it was asked for.
    pub cleaned: Option<RgbaImage>,
    /// Each translation drawn, in reading order.
    pub texts: Vec<Lettered>,
}

/// A block's translation as it was drawn.
pub struct Lettered {
    pub block: LayerId,
    /// What it draws, in page pixels.
    pub bounds: kurbo::Rect,
    /// The room it was set in, its frame's outline on the page, as a
    /// polygon; empty for point text.
    pub room: Vec<(f64, f64)>,
    pub text: ResolvedText,
}

/// `text`'s frame on the page as a polygon: a box's corners, or a path's
/// curves flattened to within a quarter of a pixel.
fn room(text: &Text) -> Vec<(f64, f64)> {
    let outline = match &text.frame {
        Frame::Point => return Vec::new(),
        Frame::Box { bounds, .. } => kurbo::Rect::from(*bounds).to_path(0.25),
        Frame::Path { path, .. } => BezPath::from(path),
    };
    let mut points = Vec::new();
    kurbo::flatten(outline, 0.25, |element| {
        if let PathEl::MoveTo(point) | PathEl::LineTo(point) = element
            && let Some(point) = text.transform.map(point)
        {
            points.push((point.x, point.y));
        }
    });
    points
}
