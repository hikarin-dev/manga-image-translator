//! Python boundary for the pinned Koharu pipeline. See UPSTREAM.md for what is
//! upstream's and what is local.
//!
//! The networks run in Python; what works on a page's pixels and geometry runs
//! here, in upstream's code. A function takes what a network found and returns
//! plain Python values (dicts, lists, bytes), so the pipeline can keep them as
//! a page's data and hand them back for the next stage.

use std::{collections::BTreeMap, path::PathBuf, sync::Mutex};

use image::{GrayImage, RgbImage};
use koharu_ml::{
    koharu_layout_highres::{
        BUBBLE_THRESHOLD, Detected, Detection, Kind, Layout, Mask, ONOMATOPOEIA_THRESHOLD,
        Typography,
    },
    yuzumarker_font_detection::Kernel,
};
use koharu_pipeline::{DetectorConfig, TranslatorConfig, shiori};
use koharu_scene::LayerId;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyBytes, PyDict, PyList},
};
use rayon::prelude::*;

// Page and mask buffers arrive as `PyBackedBytes`: a view of the caller's
// `bytes`. A `Vec<u8>` parameter is filled one Python integer per byte with
// the GIL held, during which every other thread of the worker stalls.

fn mask_from(value: &Bound<'_, PyAny>) -> PyResult<Mask> {
    let field = |name: &str| -> PyResult<u32> { value.get_item(name)?.extract() };
    let (x, y, width, height) = (field("x")?, field("y")?, field("width")?, field("height")?);
    let pixels: PyBackedBytes = value.get_item("pixels")?.extract()?;
    if pixels.len() != width as usize * height as usize {
        return Err(PyValueError::new_err("a mask holds a byte a pixel"));
    }
    Ok(Mask {
        x,
        y,
        width,
        height,
        pixels: pixels.to_vec(),
    })
}

fn detections_from(detections: &Bound<'_, PyList>) -> PyResult<Vec<Detection>> {
    detections
        .iter()
        .map(|detection| {
            Ok(Detection {
                label: detection.get_item("label")?.extract()?,
                score: detection.get_item("score")?.extract()?,
                bbox: detection.get_item("bbox")?.extract()?,
                mask: mask_from(&detection.get_item("mask")?)?,
            })
        })
        .collect()
}

fn mask_to<'py>(py: Python<'py>, mask: &Mask) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    value.set_item("x", mask.x)?;
    value.set_item("y", mask.y)?;
    value.set_item("width", mask.width)?;
    value.set_item("height", mask.height)?;
    value.set_item("pixels", PyBytes::new(py, &mask.pixels))?;
    Ok(value)
}

fn typography_to<'py>(py: Python<'py>, found: &Typography) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    value.set_item("vertical", found.vertical)?;
    value.set_item("tilt", found.tilt)?;
    value.set_item("size", found.size)?;
    value.set_item("stroke_width", found.stroke_width)?;
    // A colour as a tuple: an array of bytes would arrive as `bytes`.
    let colour = |[red, green, blue]: [u8; 3]| (red, green, blue);
    value.set_item("ink", found.ink.map(colour))?;
    value.set_item("paper", found.paper.map(colour))?;
    match found.outline {
        Some(outline) => {
            let band = PyDict::new(py);
            band.set_item("color", colour(outline.color))?;
            band.set_item("width", outline.width)?;
            value.set_item("outline", band)?;
        }
        None => value.set_item("outline", py.None())?,
    }
    Ok(value)
}

/// A page's layout from what the layout network found on it.
///
/// `page` is the page's RGB pixels, row-major; `detections` is the list
/// `koharu_layout_model.postprocess` returns. Returns the layout as upstream's
/// `Detected::layout` builds it, with each lettering's typography as
/// `Lettering::typography` measures it:
///
/// - `lettering`: text and onomatopoeia in reading order, each with `kind`
///   (`text` or `onomatopoeia`), `score`, `bbox`, `mask` (its glyphs),
///   `bubble` and `panel` (indices, or None), `room` (an SVG path, or None)
///   and `typography` (or None when its block holds no ink);
/// - `bubbles`: each with `score`, `bbox`, `mask`, `outline` (an SVG path),
///   `lettering` (indices) and `panel`;
/// - `panels`, in reading order: each with `score`, `bbox` and `mask`.
#[pyfunction]
fn layout<'py>(
    py: Python<'py>,
    page: PyBackedBytes,
    width: u32,
    height: u32,
    detections: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyDict>> {
    if page.len() != width as usize * height as usize * 3 {
        return Err(PyValueError::new_err("a page holds three bytes a pixel"));
    }
    let detections = detections_from(detections)?;

    let (layout, typography): (Layout, Vec<Option<Typography>>) = py.allow_threads(|| {
        let page = RgbImage::from_raw(width, height, page.to_vec())
            .expect("the page's size was checked");
        let layout = Detected::new(detections).layout(&page);
        let typography = layout
            .lettering
            .par_iter()
            .map(|lettering| lettering.typography(&page))
            .collect();
        (layout, typography)
    });

    let letterings = PyList::empty(py);
    for (lettering, typography) in layout.lettering.iter().zip(&typography) {
        let value = PyDict::new(py);
        value.set_item(
            "kind",
            match lettering.kind {
                Kind::Text => "text",
                Kind::Onomatopoeia => "onomatopoeia",
            },
        )?;
        value.set_item("score", lettering.score)?;
        value.set_item("bbox", lettering.bbox)?;
        value.set_item("mask", mask_to(py, &lettering.mask)?)?;
        value.set_item("bubble", lettering.bubble)?;
        value.set_item("panel", lettering.panel)?;
        value.set_item("room", lettering.room.as_ref().map(kurbo::BezPath::to_svg))?;
        match typography {
            Some(found) => value.set_item("typography", typography_to(py, found)?)?,
            None => value.set_item("typography", py.None())?,
        }
        letterings.append(value)?;
    }
    let bubbles = PyList::empty(py);
    for bubble in &layout.bubbles {
        let value = PyDict::new(py);
        value.set_item("score", bubble.score)?;
        value.set_item("bbox", bubble.bbox)?;
        value.set_item("mask", mask_to(py, &bubble.mask)?)?;
        value.set_item("outline", bubble.outline.to_svg())?;
        value.set_item("lettering", &bubble.lettering)?;
        value.set_item("panel", bubble.panel)?;
        bubbles.append(value)?;
    }
    let panels = PyList::empty(py);
    for panel in &layout.panels {
        let value = PyDict::new(py);
        value.set_item("score", panel.score)?;
        value.set_item("bbox", panel.bbox)?;
        value.set_item("mask", mask_to(py, &panel.mask)?)?;
        panels.append(value)?;
    }
    let result = PyDict::new(py);
    result.set_item("width", layout.width)?;
    result.set_item("height", layout.height)?;
    result.set_item("lettering", letterings)?;
    result.set_item("bubbles", bubbles)?;
    result.set_item("panels", panels)?;
    Ok(result)
}

/// An error of the pipeline's, with its causes, as Python's.
fn failed(error: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{error:#}"))
}

fn layer(id: &str) -> PyResult<LayerId> {
    id.parse()
        .map_err(|_| PyValueError::new_err(format!("{id} is no layer's id")))
}

/// An image as Python takes it: its width, its height, and its bytes,
/// row-major, three a pixel for RGB and four for RGBA.
type Pixels<'py> = (u32, u32, Bound<'py, PyBytes>);

/// Sets what fetches a file of a Hugging Face repository the pipeline needs
/// (the renderer's bundled fonts) and gives its path:
/// `resolver(kind, repository, commit, file) -> str`, `kind` being `model` or
/// `dataset`. Called from a render's thread, the first time a file is asked
/// for; it may block. Once for the process.
#[pyfunction]
fn set_resolver(resolver: Py<PyAny>) {
    koharu_runtime::set_resolver(Box::new(move |repository, file| {
        Python::with_gil(|py| {
            let kind = match repository.kind {
                koharu_runtime::Kind::Model => "model",
                koharu_runtime::Kind::Dataset => "dataset",
            };
            let path: PathBuf = resolver
                .call1(py, (kind, repository.id, repository.commit, file))
                .and_then(|path| path.extract(py))
                .map_err(|error| anyhow::anyhow!("couldn't fetch {file}: {error}"))?;
            Ok(path)
        })
    }));
}

/// A job's pages, in a project in memory: upstream's scene, which its stages
/// read and write. Pages of one job share a book because placement letters a
/// page by its book's readings (its dialogue's face and weight).
#[pyclass]
struct Book(shiori::Book);

#[pymethods]
impl Book {
    #[new]
    fn new() -> PyResult<Self> {
        shiori::Book::new().map(Self).map_err(failed)
    }

    /// A new last page whose scan is `scan`, an encoded image (any format the
    /// `image` crate reads; a binary PPM costs nothing to make or read).
    fn add(&self, py: Python<'_>, scan: PyBackedBytes) -> PyResult<Page> {
        py.allow_threads(|| self.0.add(scan.to_vec()))
            .map(Page)
            .map_err(failed)
    }
}

/// What the layout network found on a page, laid out, between the two halves
/// of detection: `Page.found` makes it and `Page.detected` takes it.
/// A block's source as `Page.sources` and `Page.blocks` give it.
fn source_to<'py>(
    py: Python<'py>,
    source: shiori::Source,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    value.set_item("block", source.block.to_string())?;
    value.set_item("text", source.text)?;
    value.set_item("language", source.language.to_string())?;
    value.set_item("sfx", source.sfx)?;
    value.set_item("box", source.bounds.map(|at| [at.x0, at.y0, at.x1, at.y1]))?;
    value.set_item("size", source.size)?;
    value.set_item("vertical", source.vertical)?;
    Ok(value)
}

#[pyclass]
struct Found(Mutex<Option<shiori::Found>>);

#[pymethods]
impl Found {
    /// The crops the font network reads, RGB; empty unless styles are read.
    fn crops<'py>(&self, py: Python<'py>) -> PyResult<Vec<Pixels<'py>>> {
        let found = self.0.lock().expect("no holder panicked");
        let found = found
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the page's detection was written"))?;
        Ok(found
            .crops()
            .map(|crop| (crop.width(), crop.height(), PyBytes::new(py, crop.as_raw())))
            .collect())
    }

    /// How many letterings the page has: the length `Page.detected` takes.
    fn letterings(&self) -> PyResult<usize> {
        let found = self.0.lock().expect("no holder panicked");
        found
            .as_ref()
            .map(shiori::Found::letterings)
            .ok_or_else(|| PyValueError::new_err("the page's detection was written"))
    }

    /// Each lettering's font reading, for `Page.detected`: `readings`, each
    /// of `crops()`'s kernels and their probabilities in order, averaged for
    /// the lettering the crops are of; None for one no crop was read of.
    fn read(
        &self,
        readings: Vec<BTreeMap<String, f32>>,
    ) -> PyResult<Vec<Option<BTreeMap<String, f32>>>> {
        let readings = readings
            .into_iter()
            .map(kernels_from)
            .collect::<PyResult<Vec<_>>>()?;
        let found = self.0.lock().expect("no holder panicked");
        let found = found
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the page's detection was written"))?;
        let read = found.read(readings).map_err(failed)?;
        Ok(read
            .into_iter()
            .map(|read| {
                read.map(|read| {
                    read.into_iter()
                        .map(|(kernel, probability)| {
                            let name = serde_json::to_value(kernel)
                                .ok()
                                .and_then(|name| name.as_str().map(str::to_owned))
                                .expect("a kernel's name is a string");
                            (name, probability)
                        })
                        .collect()
                })
            })
            .collect())
    }
}

/// A font reading from Python: each kernel's name and its probability.
fn kernels_from(read: BTreeMap<String, f32>) -> PyResult<BTreeMap<Kernel, f32>> {
    read.into_iter()
        .map(|(kernel, probability)| {
            let kernel: Kernel = serde_json::from_value(kernel.as_str().into())
                .map_err(|_| PyValueError::new_err(format!("{kernel} is no font kernel")))?;
            Ok((kernel, probability))
        })
        .collect()
}

/// A page of a book. Its methods are the stages, each split where a network
/// of the server's runs; all of them release the GIL while they work.
#[pyclass]
struct Page(shiori::Page);

#[pymethods]
impl Page {
    /// The page's width and height.
    fn size(&self) -> PyResult<(u32, u32)> {
        self.0.size().map_err(failed)
    }

    /// Detection, after the layout network: `detections`, the list
    /// `koharu_layout_model.postprocess` returns, laid out and measured on the
    /// scan. `style` asks for the crops whose font is read; `dilation` is how
    /// far a block's mask reaches past its glyphs, upstream's 3 when None.
    /// None for a page without a scan.
    #[pyo3(signature = (detections, style, dilation=None))]
    fn found(
        &self,
        py: Python<'_>,
        detections: &Bound<'_, PyList>,
        style: bool,
        dilation: Option<u8>,
    ) -> PyResult<Option<Found>> {
        let detections = detections_from(detections)?;
        let config = DetectorConfig {
            style,
            dilation,
            ..DetectorConfig::default()
        };
        let found = py
            .allow_threads(|| self.0.found(detections, &config))
            .map_err(failed)?;
        Ok(found.map(|found| Found(Mutex::new(Some(found)))))
    }

    /// Detection's end: the page's panels, balloons and blocks written in
    /// place of the ones there. `kernels` is each lettering's font reading,
    /// as `found.read` gives them or as an earlier run's did; `model` names
    /// the detector.
    fn detected(
        &self,
        py: Python<'_>,
        found: &Found,
        kernels: Vec<Option<BTreeMap<String, f32>>>,
        model: &str,
    ) -> PyResult<()> {
        let kernels = kernels
            .into_iter()
            .map(|read| read.map(kernels_from).transpose())
            .collect::<PyResult<Vec<_>>>()?;
        let found = (found.0.lock().expect("no holder panicked").take())
            .ok_or_else(|| PyValueError::new_err("the page's detection was written"))?;
        py.allow_threads(|| self.0.detected(found, kernels, model))
            .map_err(failed)
    }

    /// Each block's id and its crop for the OCR network, RGB, in reading
    /// order: the scan in its source's frame, its neighbours' glyphs blanked.
    fn crops<'py>(&self, py: Python<'py>) -> PyResult<Vec<(String, Pixels<'py>)>> {
        let crops = py.allow_threads(|| self.0.crops()).map_err(failed)?;
        Ok(crops
            .into_iter()
            .map(|crop| {
                let image = &crop.image;
                let pixels = (image.width(), image.height(), PyBytes::new(py, image.as_raw()));
                (crop.block.to_string(), pixels)
            })
            .collect())
    }

    /// Writes each block's text as `model` read it, in `language`, a BCP 47
    /// tag (`und` for a model that reads several and doesn't say which).
    fn recognized(
        &self,
        py: Python<'_>,
        texts: Vec<(String, String)>,
        language: &str,
        model: &str,
    ) -> PyResult<()> {
        let texts = texts
            .into_iter()
            .map(|(id, text)| Ok((layer(&id)?, text)))
            .collect::<PyResult<Vec<_>>>()?;
        py.allow_threads(|| self.0.recognized(texts, language, model))
            .map_err(failed)
    }

    /// The page's texts for the translator, in reading order: each a dict of
    /// `block`, `text`, `language` and `sfx`, with where the original
    /// lettering lies (`box`: `x0, y0, x1, y1` in page pixels), its measured
    /// `size` and whether it's `vertical`.
    fn sources<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.sources().into_iter().map(|source| source_to(py, source)).collect()
    }

    /// Every block as `sources` gives one, read or not, in reading order:
    /// where detection found each text, before OCR (`text` is then empty).
    fn blocks<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.blocks().into_iter().map(|source| source_to(py, source)).collect()
    }

    /// Places and writes each block's translation into `target`, a BCP 47
    /// tag; `model` names the translator.
    fn translated(
        &self,
        py: Python<'_>,
        translations: Vec<(String, String)>,
        target: &str,
        model: &str,
    ) -> PyResult<()> {
        let translations = translations
            .into_iter()
            .map(|(id, text)| Ok((layer(&id)?, text)))
            .collect::<PyResult<Vec<_>>>()?;
        let config = TranslatorConfig {
            model: model.to_owned(),
            target: target
                .parse()
                .map_err(|_| PyValueError::new_err(format!("{target} is no language's tag")))?,
            ..TranslatorConfig::default()
        };
        py.allow_threads(|| self.0.translated(translations, &config))
            .map_err(failed)
    }

    /// Cleans the page's blocks, or only those `only` names, leaving the
    /// others' lettering as drawn: the fill tiers, then LaMa on the windows
    /// they left. `pad_forward(width, height, image, mask) -> bytes` is the
    /// network on one window, RGB and its mask in and RGB out, as IOPaint's
    /// `_pad_forward`; it's called from this thread, once a window, with the
    /// GIL. Returns how many blocks were cleaned and by what.
    #[pyo3(signature = (pad_forward, only=None))]
    fn inpaint<'py>(
        &self,
        py: Python<'py>,
        pad_forward: Py<PyAny>,
        only: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let only = only
            .map(|only| only.iter().map(|id| layer(id)).collect::<PyResult<Vec<_>>>())
            .transpose()?;
        let network = move |image: &RgbImage, mask: &GrayImage| {
            let (width, height) = image.dimensions();
            Python::with_gil(|py| -> anyhow::Result<RgbImage> {
                let arguments = (
                    width,
                    height,
                    PyBytes::new(py, image.as_raw()),
                    PyBytes::new(py, mask.as_raw()),
                );
                let drawn: PyBackedBytes = pad_forward
                    .call1(py, arguments)
                    .and_then(|drawn| drawn.extract(py))
                    .map_err(|error| anyhow::anyhow!("the inpainting network failed: {error}"))?;
                RgbImage::from_raw(width, height, drawn.to_vec())
                    .ok_or_else(|| anyhow::anyhow!("the inpainting network drew another size"))
            })
        };
        let cleaned = py
            .allow_threads(|| self.0.inpaint(Box::new(network), "", only))
            .map_err(failed)?;
        let value = PyDict::new(py);
        value.set_item("blocks", cleaned.blocks)?;
        value.set_item("color", cleaned.color)?;
        value.set_item("smooth", cleaned.smooth)?;
        value.set_item("model", cleaned.model)?;
        Ok(value)
    }

    /// The page drawn: `(width, height, pixels, cleaned, texts)`. `pixels`
    /// is RGBA: its scan, each block's clean-up, and its translations.
    /// `cleaned` is the same page without its lettering, when asked for.
    /// `texts` has one entry a translation drawn, in reading order: its
    /// block, the `box` it draws in (`x0, y0, x1, y1` in page pixels), the
    /// `room` it was set in (a polygon on the page), and what its layout
    /// resolved to, its first run speaking for its face, size and paint.
    #[pyo3(signature = (cleaned=false))]
    fn render<'py>(
        &self,
        py: Python<'py>,
        cleaned: bool,
    ) -> PyResult<(u32, u32, Bound<'py, PyBytes>, Option<Bound<'py, PyBytes>>, Vec<Bound<'py, PyDict>>)>
    {
        let drawn = py.allow_threads(|| self.0.render(cleaned)).map_err(failed)?;
        // A colour as a tuple: an array of bytes would arrive as `bytes`.
        let channels = |color: koharu_scene::Color| -> (u8, u8, u8) {
            let [r, g, b, _] = color.components.map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8);
            (r, g, b)
        };
        let mut texts = Vec::with_capacity(drawn.texts.len());
        for lettered in &drawn.texts {
            let text = &lettered.text;
            let value = PyDict::new(py);
            let bounds = lettered.bounds;
            value.set_item("block", lettered.block.to_string())?;
            value.set_item("box", [bounds.x0, bounds.y0, bounds.x1, bounds.y1])?;
            value.set_item("room", &lettered.room)?;
            value.set_item("lines", text.lines.len())?;
            value.set_item("line_height", text.line_height)?;
            value.set_item("scale", text.scale)?;
            value.set_item("overflowed", text.overflowed)?;
            value.set_item("hyphens", &text.hyphens)?;
            value.set_item("rtl", text.rtl)?;
            value.set_item(
                "align",
                match text.align {
                    koharu_scene::Align::Start => "start",
                    koharu_scene::Align::Center => "center",
                    koharu_scene::Align::End => "end",
                    koharu_scene::Align::Justify => "justify",
                },
            )?;
            if let Some(run) = text.runs.first() {
                value.set_item("font", &run.post_script_name)?;
                value.set_item("bold", run.faux_bold)?;
                value.set_item("italic", run.faux_italic)?;
                value.set_item("size", run.size)?;
                value.set_item("fill", channels(run.fill))?;
                value.set_item("stroke", run.stroke.map(|(color, _)| channels(color)))?;
                value.set_item("stroke_width", run.stroke.map_or(0.0, |(_, width)| width))?;
            }
            texts.push(value);
        }
        let image = &drawn.image;
        Ok((
            image.width(),
            image.height(),
            PyBytes::new(py, image.as_raw()),
            drawn.cleaned.as_ref().map(|cleaned| PyBytes::new(py, cleaned.as_raw())),
            texts,
        ))
    }

    /// The page as the book holds it now, as JSON: its layers, with each
    /// block's source, translation and attributes.
    fn scene(&self) -> PyResult<String> {
        Ok(self.0.scene().map_err(failed)?.to_string())
    }
}

#[pymodule]
fn shiori_koharu(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(layout, module)?)?;
    module.add_function(wrap_pyfunction!(set_resolver, module)?)?;
    module.add_class::<Book>()?;
    module.add_class::<Page>()?;
    module.add_class::<Found>()?;
    // The thresholds upstream keeps in place of the checkpoint's own.
    module.add("ONOMATOPOEIA_THRESHOLD", ONOMATOPOEIA_THRESHOLD)?;
    module.add("BUBBLE_THRESHOLD", BUBBLE_THRESHOLD)?;
    Ok(())
}
