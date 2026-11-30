//! Original synthetic RDNA2. A private s4 loop counter controls termination, while s5
//! accumulates three per iteration and is the only scalar value stored to the UAV.
//! Each one-invocation workgroup writes its own element using the group ID at s8.
pub fn words(iterations: u32) -> Vec<u32> {
    assert!(iterations > 0);
    let sop1 = |op: u32, d: u32, s: u32| (0b1011_1110_1u32 << 23) | (d << 16) | (op << 8) | s;
    let sop2 =
        |op: u32, d: u32, a: u32, b: u32| (0b10u32 << 30) | (op << 23) | (d << 16) | (b << 8) | a;
    let sopc = |op: u32, a: u32, b: u32| (0b1011_1111_0u32 << 23) | (op << 16) | (b << 8) | a;
    let sopp = |op: u32, i: i16| (0b1011_1111_1u32 << 23) | (op << 16) | u32::from(i as u16);
    let vop1 = |op: u32, d: u32, s: u32| (0b0111_111u32 << 25) | (d << 17) | (op << 9) | s;
    let vop2 = |op: u32, d: u32, a: u32, b: u32| (op << 25) | (d << 17) | (b << 9) | a;
    vec![
        sop1(3, 4, 128),    // s4 = 0
        sop1(3, 5, 128),    // s5 = 0
        sop2(0, 4, 4, 129), // ++s4
        sop2(0, 5, 5, 131), // s5 += 3
        sopc(10, 4, 255),
        iterations,    // s_cmp_lt_u32 s4, iterations
        sopp(5, -5),   // s_cbranch_scc1 back to the increments
        vop1(1, 1, 5), // output bits = s5
        vop1(1, 3, 8),
        vop2(0x1a, 3, 130, 3), // byte offset = group.x * 4
        (0b111000u32 << 26) | (0x1c << 18) | (1 << 12),
        (128 << 24) | (1 << 16) | (1 << 8) | 3, // buffer_store_dword v1, v3
        sopp(1, 0),
    ]
}
