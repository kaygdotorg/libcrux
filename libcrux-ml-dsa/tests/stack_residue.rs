//! Stack residue probe for ML-DSA-65 key generation and signing.
//!
//! Each probe runs one operation on a fresh thread, then copies the stack
//! memory below the caller's frame (where the operation's frames lived) and
//! searches it for seeds that only exist inside the operation:
//!
//! - key generation: the randomness `xi` and the secret seeds `rho'` and `K`,
//! - signing: the randomness `rnd`, the mask seed `rho''` and `K`, which
//!   otherwise only lives in the caller's signing key.
//!
//! The expected values are recomputed here with SHAKE256 (FIPS 204,
//! Algorithms 6 and 7), so the probe needs no access to crate internals.
//! A control probe first leaves a known pattern in a dead frame and checks
//! that the scan finds it; without that the other probes would prove nothing.
//!
//! Reading dead stack memory is outside what Rust defines, so this is a
//! diagnostic for Linux on x86-64 and AArch64 only, not a portable test.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(miri),
    feature = "mldsa65"
))]

use libcrux_ml_dsa::ml_dsa_65;

const STACK_SIZE: usize = 8 << 20;
const SCAN_SIZE: usize = 1 << 20;
/// Skip the bytes right below the snapshot frame. Calls made while copying
/// overwrite them, and they belong to the harness, not to the operation.
const SKIP: usize = 2048;
/// Report a needle when any aligned 16-byte piece of it survives.
const PIECE: usize = 16;

/// Copy the stack bytes below this frame into `out`.
#[inline(never)]
fn snapshot_below(out: &mut [u8]) {
    let anchor = 0u8;
    let top = core::hint::black_box(&anchor as *const u8) as usize;
    let base = top - SKIP - out.len();
    let dst = out.as_mut_ptr();
    let mut i = 0;
    while i < out.len() {
        // SAFETY: the range lies inside this thread's stack mapping (the
        // thread has STACK_SIZE bytes and this frame is near its top). The
        // bytes are dead frames, read only as plain bytes.
        unsafe { dst.add(i).write(core::ptr::read_volatile((base + i) as *const u8)) };
        i += 1;
    }
}

/// Run `work` below a padding frame, so all of its frames sit deeper than
/// the bytes `snapshot_below` skips.
#[inline(never)]
fn run<F: FnOnce()>(work: F) {
    let mut pad = [0u8; 2 * SKIP];
    core::hint::black_box(&mut pad);
    work();
    core::hint::black_box(&mut pad);
}

/// Run `work` on a fresh thread and return the needles found below its frame.
fn residue<F: FnOnce() + Send + 'static>(work: F, needles: Vec<(&'static str, Vec<u8>)>) -> Vec<String> {
    std::thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(move || {
            let mut stack = vec![0u8; SCAN_SIZE];
            run(work);
            snapshot_below(&mut stack);
            let mut found = Vec::new();
            for (name, needle) in &needles {
                for (k, piece) in needle.chunks_exact(PIECE).enumerate() {
                    let hits = stack.windows(PIECE).filter(|w| *w == piece).count();
                    if hits > 0 {
                        found.push(format!("{name}[{}..{}] x{hits}", k * PIECE, (k + 1) * PIECE));
                    }
                }
            }
            found
        })
        .unwrap()
        .join()
        .unwrap()
}

fn pattern(tag: u8, len: usize) -> Vec<u8> {
    libcrux_sha3::shake256::<64>(&[tag; 8])[..len].to_vec()
}

#[inline(never)]
fn leave_pattern_in_dead_frame(p: &[u8; 64]) {
    let mut local = [0u8; 64];
    local.copy_from_slice(p);
    core::hint::black_box(&mut local);
}

#[test]
fn control_probe_sees_a_dead_frame() {
    let p: [u8; 64] = pattern(0xc0, 64).try_into().unwrap();
    let boxed = Box::new(p);
    let found = residue(move || leave_pattern_in_dead_frame(&boxed), vec![("control", p.to_vec())]);
    assert!(!found.is_empty(), "the scan did not find the control pattern");
}

/// The secrets of FIPS 204 Algorithm 6 for `xi`: (rho', K).
fn keygen_seeds(xi: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let mut input = xi.to_vec();
    input.extend_from_slice(&[6, 5]); // k, l for ML-DSA-65
    let expanded = libcrux_sha3::shake256::<128>(&input);
    (expanded[32..96].to_vec(), expanded[96..128].to_vec())
}

/// The mask seed rho'' of FIPS 204 Algorithm 7 for pure ML-DSA.
fn mask_seed(sk: &[u8], message: &[u8], context: &[u8], rnd: &[u8; 32]) -> Vec<u8> {
    let (key, tr) = (&sk[32..64], &sk[64..128]);
    let mut m = tr.to_vec();
    m.extend_from_slice(&[0, context.len() as u8]);
    m.extend_from_slice(context);
    m.extend_from_slice(message);
    let mu = libcrux_sha3::shake256::<64>(&m);
    let mut input = key.to_vec();
    input.extend_from_slice(rnd);
    input.extend_from_slice(&mu);
    libcrux_sha3::shake256::<64>(&input).to_vec()
}

type KeyGen = fn([u8; 32], &mut [u8; 4032], &mut [u8; 1952]);
type Sign = fn(&[u8; 4032], &[u8], &[u8], [u8; 32], &mut [u8; 3309]) -> Result<(), libcrux_ml_dsa::SigningError>;

fn keygen_leaves_no_seeds(generate: KeyGen) {
    let xi: [u8; 32] = pattern(0x01, 32).try_into().unwrap();
    let (rho_prime, key) = keygen_seeds(&xi);
    let input = Box::new(xi);
    let found = residue(
        move || {
            let mut sk = Box::new([0u8; 4032]);
            let mut vk = Box::new([0u8; 1952]);
            let mut r = *input;
            generate(r, &mut sk, &mut vk);
            // The harness's own copy is its business, not the library's.
            for b in r.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
        },
        vec![("xi", xi.to_vec()), ("rho'", rho_prime), ("K", key)],
    );
    assert!(found.is_empty(), "key generation left seeds on the stack: {found:?}");
}

fn sign_leaves_no_seeds(generate: KeyGen, sign: Sign) {
    let mut sk = Box::new([0u8; 4032]);
    let mut vk = Box::new([0u8; 1952]);
    generate(pattern(0x02, 32).try_into().unwrap(), &mut sk, &mut vk);
    let rnd: [u8; 32] = pattern(0x03, 32).try_into().unwrap();
    let (message, context) = (b"stack residue probe".to_vec(), b"ctx".to_vec());
    let seed = mask_seed(&sk[..], &message, &context, &rnd);
    let key = sk[32..64].to_vec();
    let input = Box::new(rnd);
    let found = residue(
        move || {
            let mut signature = Box::new([0u8; 3309]);
            let mut r = *input;
            sign(&sk, &message, &context, r, &mut signature).unwrap();
            for b in r.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
        },
        vec![("rnd", rnd.to_vec()), ("rho''", seed), ("K", key)],
    );
    assert!(found.is_empty(), "signing left seeds on the stack: {found:?}");
}

#[test]
fn portable_keygen_leaves_no_seeds() {
    keygen_leaves_no_seeds(ml_dsa_65::portable::generate_key_pair_mut);
}

#[test]
fn portable_sign_leaves_no_seeds() {
    sign_leaves_no_seeds(ml_dsa_65::portable::generate_key_pair_mut, ml_dsa_65::portable::sign_mut);
}

#[cfg(all(feature = "simd256", target_arch = "x86_64"))]
#[test]
fn avx2_keygen_leaves_no_seeds() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    keygen_leaves_no_seeds(ml_dsa_65::avx2::generate_key_pair_mut);
}

#[cfg(all(feature = "simd256", target_arch = "x86_64"))]
#[test]
fn avx2_sign_leaves_no_seeds() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    sign_leaves_no_seeds(ml_dsa_65::avx2::generate_key_pair_mut, ml_dsa_65::avx2::sign_mut);
}

#[cfg(all(feature = "simd128", target_arch = "aarch64"))]
#[test]
fn neon_keygen_leaves_no_seeds() {
    keygen_leaves_no_seeds(ml_dsa_65::neon::generate_key_pair_mut);
}

#[cfg(all(feature = "simd128", target_arch = "aarch64"))]
#[test]
fn neon_sign_leaves_no_seeds() {
    sign_leaves_no_seeds(ml_dsa_65::neon::generate_key_pair_mut, ml_dsa_65::neon::sign_mut);
}
