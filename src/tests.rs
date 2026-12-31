#[cfg(any(
    feature = "ptx",
    feature = "amd",
    feature = "spirv",
    feature = "mesa",
    feature = "vulkan"
))]
use super::*;

/// Every kernel is PTX, with entry points of its own and nothing unresolved.
#[cfg(feature = "ptx")]
#[test]
fn the_ptx_is_whole() {
    for name in NAMES {
        let ptx = ptx(name).unwrap();
        assert!(ptx.contains(&format!(".entry {name}_")), "{name}");
        assert!(!ptx.contains(".extern"), "{name}: an unresolved symbol");
    }
}

/// Every kernel is there for every family of AMD's chips.
#[cfg(feature = "amd")]
#[test]
fn the_amd_objects_are_whole() {
    for name in NAMES {
        let raw = amd(name).unwrap();
        let word = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()) as usize;
        assert!(raw.starts_with(b"__CLANG_OFFLOAD_BUNDLE__"), "{name}");
        let (mut at, mut chips) = (32, Vec::new());
        for _ in 0..word(24) {
            let (offset, size, len) = (word(at), word(at + 8), word(at + 16));
            let target = std::str::from_utf8(&raw[at + 24..at + 24 + len]).unwrap();
            at += 24 + len;
            if let Some(chip) = target.strip_prefix("hipv4-amdgcn-amd-amdhsa--") {
                let object = &raw[offset..offset + size];
                assert!(object.starts_with(b"\x7fELF"), "{name} {chip}");
                // In the notes, which are MessagePack: true is 0xc3. Such a
                // kernel's stack is a guess of HIP's.
                let unbounded = b".uses_dynamic_stack\xc3";
                assert!(
                    !object.windows(unbounded.len()).any(|w| w == unbounded),
                    "{name} {chip}: a kernel makes a call"
                );
                chips.push(chip);
            }
        }
        assert_eq!(
            chips,
            [
                "gfx803",
                "gfx9-generic",
                "gfx90a",
                "gfx9-4-generic",
                "gfx10-1-generic",
                "gfx10-3-generic",
                "gfx11-generic",
                "gfx12-generic"
            ],
            "{name}"
        );
    }
}

/// Every kernel is SPIR-V 1.2.
#[cfg(feature = "spirv")]
#[test]
fn the_spirv_is_whole() {
    for name in NAMES {
        let raw = spirv(name).unwrap();
        let word = |i: usize| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!((word(0), word(1)), (0x0723_0203, 0x0001_0200), "{name}");
    }
}

/// Mesa's reader takes no generic pointers, no tables in global memory and no
/// constant expressions; given them it stops the process, or never comes back.
#[cfg(feature = "mesa")]
#[test]
fn the_spirv_for_mesa_is_what_mesa_reads() {
    const CAPABILITY: u32 = 17;
    const CONSTANT_EXPRESSION: u32 = 52;
    const VARIABLE: u32 = 59;
    const GENERIC_POINTER: u32 = 38;
    const CONSTANT_MEMORY: u32 = 0;
    for name in NAMES {
        let raw = mesa(name).unwrap();
        let words: Vec<u32> = raw
            .as_chunks()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        assert_eq!(words[..2], [0x0723_0203, 0x0001_0200], "{name}");
        let mut at = 5;
        while at < words.len() {
            let (length, code) = ((words[at] >> 16) as usize, words[at] & 0xffff);
            let of = &words[at + 1..at + length];
            assert_ne!(code, CONSTANT_EXPRESSION, "{name}");
            assert!(
                code != CAPABILITY || of[0] != GENERIC_POINTER,
                "{name}: generic pointers"
            );
            // With a fourth word, which is what it starts as.
            assert!(
                code != VARIABLE || of.len() < 4 || of[2] == CONSTANT_MEMORY,
                "{name}: a table that is not constant memory"
            );
            at += length;
        }
    }
}

/// Every kernel that a card has through CUDA is a shader too.
#[cfg(all(feature = "vulkan", feature = "ptx"))]
#[test]
fn there_is_a_shader_for_every_kernel() {
    for name in NAMES {
        let raw = vulkan(name).unwrap();
        let word = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
        let (mut at, mut found) = (0, Vec::new());
        while at < raw.len() {
            let length = word(at) as usize;
            found.push(std::str::from_utf8(&raw[at + 4..at + 4 + length]).unwrap());
            at += 4 + length;
            assert_eq!(
                (word(at + 4), word(at + 8)),
                (0x0723_0203, 0x0001_0500),
                "{name}"
            );
            at += 4 + 4 * word(at) as usize;
        }
        assert_eq!(at, raw.len(), "{name}");
        let ptx = ptx(name).unwrap();
        let mut wanted: Vec<_> = ptx
            .split(".visible .entry ")
            .skip(1)
            .map(|rest| rest.split('(').next().unwrap())
            .collect();
        found.sort_unstable();
        wanted.sort_unstable();
        assert_eq!(found, wanted, "{name}");
    }
}

#[test]
fn an_unknown_name_has_no_kernels() {
    #[cfg(feature = "ptx")]
    assert!(ptx("vp9").is_none());
    #[cfg(feature = "amd")]
    assert!(amd("vp9").is_err());
    #[cfg(feature = "spirv")]
    assert!(spirv("vp9").is_err());
    #[cfg(feature = "mesa")]
    assert!(mesa("vp9").is_err());
    #[cfg(feature = "vulkan")]
    assert!(vulkan("vp9").is_err());
}
