//! Original synthetic mesh-to-compute shader for `check_mesh_barrier.cjs`.
//! Each lane writes its index plus one to LDS, synchronizes inside or after a
//! four-iteration scalar loop, reads the lane 64 positions away, and exports
//! the result into every component of its mesh vertex.
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    (0b0111111 << 25) | (d << 17) | (op << 9) | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (d << 17) | (b << 9) | a
}
fn sop1(op: u32, d: u32, s: u32) -> u32 {
    (0b101111101 << 23) | (d << 16) | (op << 8) | s
}
fn sop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (0b10 << 30) | (op << 23) | (d << 16) | (b << 8) | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    (0b101111110 << 23) | (op << 16) | (b << 8) | a
}
fn sopp(op: u32, i: i16) -> u32 {
    (0b101111111 << 23) | (op << 16) | u32::from(i as u16)
}
fn ds(op: u32, a: u32, data: u32, d: u32) -> [u32; 2] {
    [(0b110110 << 26) | (op << 18), (d << 24) | (data << 8) | a]
}
fn main() {
    let mode = std::env::args().nth(1).unwrap();
    let inside = mode == "inside";
    let mut w = vec![
        sop1(3, 124, 255),
        (1 << 12) | 128,
        sopp(0x10, 9),
        vop2(0x1a, 3, 130, 0),
        vop2(0x25, 4, 129, 0),
    ];
    // Original synthetic delay: dependent reads from a zero-filled input
    // separate the two wavefronts before their LDS exchange.
    w.extend([vop1(1, 6, 128), (0b0111_110u32 << 25) | (0xC1 << 17) | 191, sopp(6, 150)]);
    for _ in 0..50 {
        w.extend([(0b111000u32 << 26) | (0x0c << 18) | (1 << 12),
            (128 << 24) | (2 << 16) | (6 << 8) | 6, sopp(0x0c, 0x3f70)]);
    }
    w.push(vop2(0x25, 4, 262, 4));
    w.extend(ds(0x0d, 3, 4, 0));
    w.push(sopp(0x0c, 0xc07fu16 as i16));
    if mode == "positive" {
        w.push(sopp(10, 0));
    } else {
        w.push(sop1(3, 20, 128));
        let start = w.len();
        if inside { w.push(sopp(10, 0)); }
        w.push(sop2(0, 20, 20, 129));
        w.push(sopc(10, 20, 132));
        let off = (start as isize - w.len() as isize - 1) as i16;
        w.push(sopp(5, off));
        if !inside { w.push(sopp(10, 0)); }
    }
    w.extend([vop2(0x1d, 5, 192, 0), vop2(0x1a, 5, 130, 5)]);
    w.extend(ds(0x36, 5, 0, 6));
    w.push(sopp(0x0c, 0xc07fu16 as i16));
    w.extend([
        (0b111110u32 << 26) | (12 << 4) | 15,
        u32::from_le_bytes([6, 6, 6, 6]),
        vop1(1, 7, 128),
        (0b111110u32 << 26) | (1 << 11) | (20 << 4) | 1,
        7,
        sopp(1, 0),
    ]);
    let bytes: Vec<_> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [128, 1, 1],
            strict_barrier_uniformity: std::env::var_os("PG6_STRICT").is_some(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    eprintln!("barriers_dropped={} barriers_split={}", out.barriers_dropped, out.barriers_split);
    print!("{}", out.wgsl);
}
