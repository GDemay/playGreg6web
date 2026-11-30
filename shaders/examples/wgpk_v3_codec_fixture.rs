//! Emit an original, inert codec fixture for cross-language inspection tests.
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::pack_v3_inspect::{V3Entry, V3Payload, write_v3_inspection_pack};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("output path required")?;
    let entries = [
        V3Entry {
            hash: 1,
            stage: ShaderStage::Vertex,
            payload: V3Payload::Wgsl("x".into()),
        },
        V3Entry {
            hash: 2,
            stage: ShaderStage::Fragment,
            payload: V3Payload::UnresolvedActiveInterstageInput("bad".into()),
        },
    ];
    std::fs::write(path, write_v3_inspection_pack(&entries)?)?;
    Ok(())
}
