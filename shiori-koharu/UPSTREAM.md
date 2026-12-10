# shiori-koharu: upstream port

The parts of Koharu's pipeline that work on a page's pixels and geometry, from
[`3fb220a6c3e265e765d95dfd14d155b0a2f23779`](https://github.com/koharu-rs/koharu/tree/3fb220a6c3e265e765d95dfd14d155b0a2f23779)
(upstream 0.117.3, 2026-12-09), behind one Python module, `shiori_koharu`.

Koharu runs its networks on its own libtorch from Rust. The backend already holds
PyTorch, so **the networks run in Python and everything else is upstream's Rust,
unchanged**: each network is a torch port with the checkpoint's parameter names,
and it hands what it found to a function here.

## What is upstream

`tools/vendor.py <clone>` copies the files it lists from the pinned commit into
`vendor/`, applies `patches/`, adds the files of `local/`, and writes upstream's
dependency versions into `Cargo.toml`; it fails when a patch no longer applies.
`vendor/` is never edited by hand without running
`tools/vendor.py <clone> --refresh-patches` afterwards, so `patches/` always
says exactly how `vendor/` differs from upstream, and `local/` holds what is ours.

| Vendored | From | Patched |
|---|---|---|
| `koharu-leptonica` | the whole crate | no |
| `koharu-scene` | the whole crate | `Session::in_memory` and `Store::in_memory` added: a project no file holds |
| `koharu-renderer` | the whole crate but its examples | no |
| `koharu-pipeline` | the crate without its scheduler, GPU thread, model loading, LLM turns and examples (`LEFT_OUT` in `tools/vendor.py`) | what named those is cut: `lib.rs`, `stages/mod.rs` (`Task`, `run`, `key`), each stage's `mod.rs` (its `async fn` that ran it) and `model.rs` (its loader; the edit inpainters), `TranslatorConfig.reasoning` |
| `koharu-ml` `koharu_layout_highres/{layout,measure,order,outlined,rooms,suppress}.rs` | as is | no |
| `koharu-ml` `koharu_layout_highres/mod.rs` | | the network (`model.rs`, `KoharuLayoutHighres`) removed; `Detected::new` added, taking the detections Python hands over; the two threshold constants made public |
| `koharu-ml` `koharu_layout_highres/processor.rs` | | reduced to the `Detection` and `Mask` types; its tensor code is ported to Python |
| `koharu-ml` `lama/mod.rs`, `lama/processor.rs` | | the network removed: `Lama::new` takes `pad_forward`, the pass on one window, which Python runs; the crop boxes for a window past 800 pixels stay |
| `koharu-ml` `yuzumarker_font_detection/mod.rs` | | reduced to the `Kernel` names |
| `koharu-ml` `Cargo.toml`, `lib.rs` | | reduced to what the above needs |

`Cargo.toml` takes upstream's dependency versions and its `imageproc` fork.
Upstream code is MIT OR Apache-2.0 (both texts in `vendor/`); the integration
keeps the backend's GPL-3.0-only.

## What is ours

- `shims/koharu-runtime`, `shims/koharu-config`: stand-ins under upstream's crate
  names for the two crates not vendored, holding only what the vendored code
  uses. `koharu-runtime` is upstream's installer and download store; of it, a
  file of a pinned Hugging Face repository (the renderer's bundled fonts), which
  the server fetches through the function `set_resolver` is given.
  `koharu-config` is the settings file; of it, the `Section` trait.
- `local/koharu-pipeline/src/shiori.rs` and `stages/*/shiori.rs`: how the server
  reaches the stages. Upstream's pipeline runs its stages itself, a project's
  pages one after another; the server keeps its own order of work, so each
  stage is a function it calls for a page, and each stage's `shiori` module,
  inside the stage, runs that stage's own code. Nothing of a stage's is made
  public by patch.
- `src/lib.rs`: the Python boundary.

## What is ported to Python

| Network | Port | Follows |
|---|---|---|
| Koharu Layout HighRes (RF-DETR Seg 2XL) | `manga_translator/detection/koharu_layout_model.py` | `koharu_layout_highres/model.rs` and `processor.rs` |
| Hayai OCR v2.7 | `manga_translator/ocr/hayai_supernova.py` | `hayai_ocr/` and the published `modeling_hayai.py` |
| YuzuMarker font detection (ResNet-50) | `manga_translator/detection/koharu_fonts.py` | `yuzumarker_font_detection/` |
| LaMa, one window | `manga_translator/inpainting/koharu_lama.py` (the generator is `inpainting_lama_mpe.py`'s) | `lama/mod.rs` `pad_forward` |

The port's deviations are listed at the top of its file and marked `[shiori]`
where they are. Its check: in float32 it gives the reference values upstream's
own checkpoint test asserts (`dev/koharu-import/check_layout_model.py`: best
bubble 0.9775 at 567.4, 547.3, 692.0, 720.9 with 18,969 mask pixels, against
0.9775, 567.3, 547.3, 692.0, 720.9 and 18,968). It runs in BF16 on CUDA, as
upstream does.

## The Python module

- `Book()`: one job's pages in a project in memory (upstream's scene). Pages
  of a job share a book because placement letters a page by its book's
  readings. `book.add(scan) -> Page`, `scan` an encoded image (a binary PPM
  costs nothing to make or read).
- `Page`, a stage a method or two, split where a network runs in Python; each
  releases the GIL:
  - `found(detections, style, dilation=None) -> Found`, then
    `detected(found, kernels, model)`: detection after the layout network.
    Between them the font network reads `found.crops()`, and
    `found.read(readings)` gathers its readings into one per lettering
    (`found.letterings()` of them; `None` where nothing was read). A stored
    page is restored by the same two calls with the kept detections and kernels;
  - `crops()` and `recognized(texts, language, model)`: OCR's crops and texts;
    `blocks()`: every block as `sources()` gives one, read or not, so where
    detection found each text is known before OCR (the server gives each
    block the default detector's lines that lie in it, `koharu_lines.py`);
  - `sources()` and `translated(translations, target, model)`: the texts to
    translate (each with its block, box, size, whether it is a sound effect
    and whether it reads down), and their placement;
  - `inpaint(pad_forward, only=None) -> dict`: the fill tiers, LaMa's windows,
    the clean-ups; `only` keeps it to those blocks;
  - `render(cleaned=False) -> (width, height, rgba, cleaned, texts)`: the page
    lettered; with `cleaned`, also the page before its lettering; `texts` says
    where and how each translation was drawn (box, room, lines, font, size,
    fill, stroke), for the layers a reader draws itself;
  - `scene() -> str` (the page as JSON), `size()`.
- `set_resolver(fn)`: what fetches a pinned Hugging Face file.
- `layout(page, width, height, detections) -> dict`: the layout alone, as
  `Page.found` computes it, for tools that draw it.
- `ONOMATOPOEIA_THRESHOLD`, `BUBBLE_THRESHOLD`: upstream's own, in place of the
  checkpoint's.

The renderer draws on the GPU through wgpu. Its caches are the process's and
bounded (1 GiB of decoded scans, 2 GiB of drawn content, which `render()` does
not add to).

## Build and test

```
cargo test --release -p koharu-ml -p koharu-leptonica -p koharu-scene -p koharu-pipeline    # upstream's unit tests
cargo test --release -p shiori-koharu    # the local patches
maturin build --release -o dist && pip install --force-reinstall --no-deps dist/*.whl
```
