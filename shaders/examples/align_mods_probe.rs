//! Synthetic dynamic-input VOP3 align source-modifier probe.
#[path = "../tests/fixtures/align_mods_shader.rs"]
mod fixture;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
fn main() {
    let mode = std::env::args().nth(1).expect("bit or byte");
    let modifier = std::env::args().nth(2).expect("modifier");
    let dst = std::env::args()
        .nth(3)
        .expect("destination")
        .parse::<u32>()
        .unwrap();
    let words = fixture::words(&mode, &modifier, dst);
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            workgroup_id_sgpr_base: Some(8),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    assert_eq!(out.bindings.len(), 1);
    assert_eq!(out.bindings[0].binding, 3);
    print!("{}", out.wgsl);
}
