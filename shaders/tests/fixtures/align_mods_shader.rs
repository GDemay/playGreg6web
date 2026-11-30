//! Original synthetic VOP3 align fixture shared by unit and WebGPU tests.
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    (0b0111_111 << 25) | (d << 17) | (op << 9) | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (d << 17) | (b << 9) | a
}
fn sopp(op: u32, i: u16) -> u32 {
    (0b1011_1111_1 << 23) | (op << 16) | u32::from(i)
}
fn mubuf(op: u32, addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [
        (0b111000u32 << 26) | (op << 18) | (1 << 12) | offset,
        (128 << 24) | (1 << 16) | (data << 8) | addr,
    ]
}
pub fn words(mode: &str, modifier: &str, dst: u32) -> Vec<u32> {
    let opcode = match mode {
        "bit" => 0x14e,
        "byte" => 0x14f,
        _ => panic!("bit or byte"),
    };
    let (abs, neg) = match modifier {
        "none" => (0, 0),
        "abs1" => (2, 0),
        "neg1" => (0, 2),
        "absneg1" => (2, 2),
        "absall" => (7, 0),
        "negall" => (0, 7),
        "absnegall" => (7, 7),
        _ => panic!("invalid modifier"),
    };
    assert!([0, 1, 2, 4].contains(&dst));
    let mut words = vec![vop1(1, 3, 8), vop2(0x1a, 3, 132, 3)];
    for (v, offset) in [(0, 0), (1, 4), (2, 8)] {
        words.extend_from_slice(&mubuf(0x0c, 3, v, offset));
    }
    words.push(sopp(0x0c, 0x3f70));
    words.extend_from_slice(&[
        (0b110101u32 << 26) | (opcode << 16) | (abs << 8) | dst,
        (neg << 29) | (258 << 18) | (257 << 9) | 256,
    ]);
    words.extend_from_slice(&mubuf(0x1c, 3, dst, 12));
    words.push(sopp(1, 0));
    words
}
