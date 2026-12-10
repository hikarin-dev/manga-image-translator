//! Koharu's models run over a project's pages: every stage on every page in
//! one click, or one stage by hand on a page, a block, or a painted area. The
//! README is the design.
//!
//! [shiori] Here the stages' own work on a page is kept, and what ran them is
//! not: the scheduler, the GPU thread, the models' loading and the LLM's turns
//! are the server's (the files are not vendored, and what named them is cut by
//! patch). `shiori` is how the server reaches each stage. The files kept whole
//! hold a little that only the scheduler called, hence the allowance.
#![allow(dead_code)]

mod config;
mod error;
mod event;
mod request;
pub mod shiori;
mod stages;

pub use config::PipelineConfig;
pub use error::{Error, Result};
pub use event::{Event, Outcome, RunId};
pub use request::{Area, Request, Stage, Target};
pub use stages::{
    detect::{Detector, DetectorConfig, Thresholds},
    inpaint::{Inpainter, InpainterConfig},
    recognize::{Recognizer, RecognizerConfig},
    translate::TranslatorConfig,
};
