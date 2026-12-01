//! `kmer_hits`, the `salmon quant --sketch` k-mer lookup kernel, for CUDA
//! through cuda-oxide (NVIDIA/cuda-rust, alpha): the Rust port of the kernel
//! (`salmon-infer/src/kmer_kernel.rs`, tested on the CPU by salmon-infer and
//! salmon-map) compiled to PTX ahead of time, where salmon's CUDA backend
//! compiles the C body with NVRTC at run time.
//!
//! NOT BUILT YET: this crate was written from cuda-oxide's book, without the
//! backend at hand. Nothing in salmon loads its PTX. Two guesses to check
//! first: that a library with a bare `#[kernel]` emits PTX (cuda-oxide's
//! library examples wrap theirs in `#[cuda_module]`, which needs the host
//! crates and so `cuda.h`), and the `inspect` line below.
//!
//! Build, on Linux or Windows; the PTX comes from the toolchain's `llc`, so
//! it should not need the CUDA toolkit or a GPU:
//!
//! ```text
//! cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust \
//!     --rev 928b8b180326eee4b1d39a43ebed3f77ab57be0a cargo-oxide
//! cargo oxide doctor
//! cargo oxide inspect --arch sm_80 > kmer_hits.ptx
//! ```
//!
//! Before any host code loads that PTX, read its `.entry` line:
//! - `#[kernel]` renames the entry `cuda_oxide_kernel_<hash>_kmer_hits`;
//! - the host (`gpu/cuda.rs`, `KmerDevice::hits`) passes nine device
//!   pointers then a `u32`, so the entry must take nine `.u64` then one `.u32`;
//! - `.target` must not be above the `compute_80` floor of the NVRTC build.

use cuda_device::{kernel, thread};

#[path = "../../src/kmer_kernel.rs"]
mod body;

/// One thread per read: read `i`'s raw hits into `hits` and `counts`. The
/// parameters are those of the C entry (`gpu/dl.rs`, `kmer_src`), in order.
#[kernel]
pub fn kmer_hits(
    seq: *const u8,
    off: *const u32,
    keys: *const u64,
    vals: *const u32,
    kstart: *const u32,
    useq: *const u64,
    prm: *const u32,
    hits: *mut u32,
    counts: *mut u32,
    n: u32,
) {
    let i = thread::index_1d().get() as u32;
    if i < n {
        // SAFETY: the host uploads the buffers of `KmerTable::device` and
        // sizes `hits` and `counts` for `n` reads (`KmerGpu::hits`).
        unsafe {
            body::map_mate(
                i, seq, off, keys, vals, kstart, useq, prm, hits, counts,
            )
        }
    }
}
