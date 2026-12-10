//! YuzuMarker.FontDetection: which of 6,150 CJK fonts set a crop of text,
//! as a torchvision ResNet-50 names it, read here as how likely each broad
//! style of font, its kernel, is: the fonts' probabilities summed by the
//! kernel table published beside the weights.
//!
//! Upstream:
//! https://github.com/JeffersonQin/YuzuMarker.FontDetection/tree/0a94e165fe2b08d2800b723290eabd120b2d3d58
//! https://huggingface.co/mayocream/yuzumarker-fontdetection/tree/c58f09e7151904f5b6d3f1e6c5678558a16d5ea9

// [shiori] The network runs in the server's Python
// (manga_translator/detection/koharu_fonts.py), which sums its fonts by the
// kernel table too; the kernels' names are all that is here.
use serde::{Deserialize, Serialize};

/// A broad style of CJK font, as the kernel table names it, following
/// Morisawa's, Founder's, and DynaComware's classifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    Antique,
    Mincho,
    Fangsong,
    Gothic,
    Rounded,
    Kaisho,
    Gyokai,
    Gyosho,
    Sosho,
    Reisho,
    Tensho,
    Kointai,
    Weibei,
    Textbook,
    Brush,
    Handwriting,
    Pop,
    Design,
    Decorative,
}
