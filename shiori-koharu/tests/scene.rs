//! The local patches to the vendored scene.

use koharu_scene::{Edit, Meta, Session};
use serde_json::json;

/// A project in memory takes edits and gives its pixels back, as one in a
/// file does, and leaves no file.
#[test]
fn a_project_in_memory_holds_a_page_and_its_pixels() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = Session::in_memory(Meta::default())?;
    session.apply(Edit {
        label: "test".to_owned(),
        ops: serde_json::from_value(json!([
            {"op": "add_page", "id": "$p", "index": 0, "size": {"width": 64, "height": 64}},
            {"op": "add_layer", "id": "$b", "page": "$p", "index": 0, "layer": {
                "kind": "block",
                "source": {"frame": {"box": {"bounds": {"x": 8.0, "y": 8.0, "width": 16.0, "height": 16.0}}}},
            }},
            {"op": "write_pixels", "layer": "$b.mask",
                "rect": {"x": 8, "y": 8, "width": 2, "height": 2}, "pixels": [255, 0, 0, 255]},
        ]))?,
    })?;
    let project = session.project();
    let page = project.pages().next().expect("a page").id;
    let blocks = project.blocks(page)?;
    assert_eq!(blocks.len(), 1);
    let mask = blocks[0].1.mask.id;
    let rect = serde_json::from_value(json!({"x": 8, "y": 8, "width": 2, "height": 2}))?;
    assert_eq!(session.pixels(mask, rect)?, [255, 0, 0, 255]);
    assert!(!std::path::Path::new(":memory:").exists());
    Ok(())
}
