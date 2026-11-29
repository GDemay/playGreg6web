//! Original synthetic RDNA2 fixtures for `tools/browser_perf/check_rdna2_loops.cjs`.
//! Both terminate after 65,538 iterations and store one result per workgroup.
use playgta6_shaders::rdna2_to_wgsl::{
    translate_rdna2_to_wgsl, Rdna2StageOverride, Rdna2TranslateOptions,
};
fn sop1(op: u32, d: u32, s: u32) -> u32 {
    (0b1011_1110_1 << 23) | (d << 16) | (op << 8) | s
}
fn sop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (0b10 << 30) | (op << 23) | (d << 16) | (b << 8) | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    (0b1011_1111_0 << 23) | (op << 16) | (b << 8) | a
}
fn sopp(op: u32, i: i16) -> u32 {
    (0b1011_1111_1 << 23) | (op << 16) | u32::from(i as u16)
}
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    (0b0111_111 << 25) | (d << 17) | (op << 9) | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (d << 17) | (b << 9) | a
}
fn main() {
    let mode = std::env::args()
        .nth(1)
        .expect("expected structured or dispatch");
    let mut words = match mode.as_str() {
        // s4 = 0; do { ++s4; } while (s4 < 65538).
        "structured" => vec![
            sop1(3, 4, 128),
            sop2(0, 4, 4, 129),
            sopc(10, 4, 255),
            65538,
            sopp(5, -4),
        ],
        // Multi-entry loop forces the production PC dispatcher: even workgroup 0
        // enters B directly, others enter A; every path increments s4 65,538 times.
        "dispatch" => vec![
            sop1(3, 4, 128),
            sop1(3, 5, 128),
            sopc(6, 8, 128),
            sopp(5, 1),
            sop2(0, 5, 5, 129),
            sop2(0, 4, 4, 129),
            sopc(10, 4, 255),
            65538,
            sopp(5, -5),
        ],
        _ => panic!("expected structured or dispatch"),
    };
    // Store s4 at byte offset workgroup_id.x * 4 in the one UAV.
    words.extend_from_slice(&[
        vop1(1, 4, 4),
        vop1(1, 3, 8),
        vop2(0x1a, 3, 130, 3),
        (0b111000u32 << 26) | (0x1c << 18) | (1 << 12),
        (128 << 24) | (1 << 16) | (4 << 8) | 3,
        sopp(1, 0),
    ]);
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            workgroup_id_sgpr_base: Some(8),
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    assert_eq!(out.bindings.len(), 1);
    assert_eq!(out.bindings[0].binding, 3);
    assert_eq!(out.wgsl.contains("switch"), mode == "dispatch");
    print!("{}", out.wgsl);
}
