//! The GPU k-mer kernel (`kmers::KMER_BODY`, in C) transliterated to Rust for
//! cuda-oxide, NVIDIA's rustc backend for CUDA: `kmer-oxide/` compiles this
//! same file to PTX. It uses `core` only and raw pointers, as the C does, on
//! the buffers of `KmerTable::device`. `KmerTable::kernel_port_hits` runs it
//! on the CPU, where the tests compare it with `KmerTable::hits`.
//!
//! Keep it in step with `KMER_BODY`, function by function.
#![allow(unsafe_code, unsafe_op_in_unsafe_fn)]
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

#[inline]
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

#[inline]
fn valid_base(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T' | b'a' | b'c' | b'g' | b't')
}

#[inline]
fn enc(b: u8) -> u64 {
    ((b >> 1) & 3) as u64
}

#[derive(Clone, Copy)]
struct Iter {
    pos: i32,
    last_inv: i32,
    len: i32,
    k: i32,
    fw: u64,
    rc: u64,
}

/// The lookup's buffers (`CTX` in the C).
#[derive(Clone, Copy)]
struct Ctx {
    keys: *const u64,
    vals: *const u32,
    aux: *const u32,
    words: *const u64,
    prm: *const u32,
}

/// `p[i]`
#[inline]
unsafe fn at<T: Copy>(p: *const T, i: u64) -> T {
    *p.add(i as usize)
}

/// Base `i` of the read `r`.
#[inline]
unsafe fn rd(r: *const u8, i: i32) -> u8 {
    *r.add(i as usize)
}

#[inline]
fn exhausted(it: &Iter) -> bool {
    it.pos > it.len - it.k
}

#[inline]
unsafe fn build_words(it: &mut Iter, r: *const u8) {
    let (mut fw, mut rc) = (0u64, 0u64);
    let mut i = 0;
    while i < it.k {
        let b = enc(rd(r, it.pos + i));
        fw |= b << (2 * i);
        rc = (rc << 2) | (b ^ 2);
        i += 1;
    }
    it.fw = fw;
    it.rc = rc;
}

#[inline]
unsafe fn find_next_valid(it: &mut Iter, r: *const u8) {
    loop {
        if it.pos + it.k > it.len {
            return;
        }
        if it.last_inv >= it.pos {
            it.pos = it.last_inv + 1;
            if it.pos + it.k > it.len {
                return;
            }
        }
        let mut i = if it.last_inv + 1 > it.pos {
            it.last_inv + 1
        } else {
            it.pos
        };
        let mut bad = false;
        while i < it.pos + it.k {
            if !valid_base(rd(r, i)) {
                it.last_inv = i;
                bad = true;
                break;
            }
            i += 1;
        }
        if !bad {
            return;
        }
    }
}

#[inline]
unsafe fn advance(it: &mut Iter, r: *const u8) -> i32 {
    let old = it.pos;
    it.pos += 1;
    let nr = it.pos + it.k - 1;
    if nr < it.len && !valid_base(rd(r, nr)) {
        it.last_inv = nr;
    }
    if it.last_inv >= it.pos {
        it.pos = it.last_inv + 1;
        find_next_valid(it, r);
        if !exhausted(it) {
            build_words(it, r);
        }
    } else if !exhausted(it) {
        let b = enc(rd(r, nr));
        it.fw = (it.fw >> 2) | (b << (2 * (it.k - 1)));
        it.rc = ((it.rc << 2) | (b ^ 2)) & ((1u64 << (2 * it.k)) - 1);
    }
    it.pos - old
}

/// k-mer id of the read k-mer, or -1; `fw_on`: forward on its unitig
#[inline]
unsafe fn lookup(
    fw: u64,
    rc: u64,
    keys: *const u64,
    vals: *const u32,
    cap: u32,
    fw_on: &mut bool,
) -> i64 {
    let key = if fw < rc { fw } else { rc };
    let mut s = (((fmix64(key) >> 32) * cap as u64) >> 32) as u32;
    loop {
        let x = at(keys, s as u64);
        if x == key {
            let v = at(vals, s as u64);
            *fw_on = (fw == key) == ((v & 1) == 1);
            return (v >> 1) as i64;
        }
        if x == u64::MAX {
            return -1;
        }
        s = if s + 1 == cap { 0 } else { s + 1 };
    }
}

#[inline]
unsafe fn emit(
    out: *mut u32,
    nh: &mut u32,
    last: &mut i32,
    hcap: u32,
    pos: i32,
    u: u32,
    fw: bool,
    cpos: i64,
) {
    if *nh < hcap {
        let o = out.add(3 * (*nh as usize));
        *o = pos as u32;
        *o.add(1) = (u << 1) | fw as u32;
        *o.add(2) = cpos as u32;
    }
    *nh += 1;
    *last = pos;
}

#[inline]
unsafe fn homopolymer(it: &Iter, r: *const u8) -> bool {
    let mut j = 1;
    while j < it.k {
        if rd(r, it.pos + j) != rd(r, it.pos) {
            return false;
        }
        j += 1;
    }
    true
}

#[inline]
unsafe fn advance_by(it: &mut Iter, r: *const u8, n: i32) -> i32 {
    if n <= 0 || exhausted(it) {
        return 0;
    }
    let old = it.pos;
    if n <= it.k {
        let mut j = 0;
        while j < n {
            advance(it, r);
            if exhausted(it) {
                break;
            }
            j += 1;
        }
    } else {
        it.pos += n;
        if it.pos + it.k > it.len {
            return it.len - old;
        }
        let mut j = it.pos;
        while j < it.pos + it.k {
            if !valid_base(rd(r, j)) {
                it.last_inv = j;
            }
            j += 1;
        }
        if it.last_inv >= it.pos {
            it.pos = it.last_inv + 1;
            find_next_valid(it, r);
        }
        if !exhausted(it) {
            build_words(it, r);
        }
    }
    it.pos - old
}

/// the `len`-mer at base `b` of the packed bases `w`
#[inline]
unsafe fn word_at(w: *const u64, b: u64, len: i32) -> u64 {
    let (i, sh) = (b / 32, 2 * (b % 32));
    let mut x = at(w, i) >> sh;
    if sh > 0 {
        x |= at(w, i + 1) << (64 - sh);
    }
    x & ((1u64 << (2 * len)) - 1)
}

/// option A: the k-mer table; the unitig, or -1
#[inline]
unsafe fn locate_a(
    fw: u64,
    rc: u64,
    c: &Ctx,
    nk: &mut i64,
    cpos: &mut i64,
    fw_on: &mut bool,
) -> i64 {
    let kstart = c.aux;
    let id = lookup(fw, rc, c.keys, c.vals, at(c.prm, 1), fw_on);
    if id < 0 {
        return -1;
    }
    let (mut lo, mut hi) = (0u32, at(c.prm, 2));
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if at(kstart, mid as u64) as i64 <= id {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    *nk = (at(kstart, lo as u64 + 1) - at(kstart, lo as u64)) as i64;
    *cpos = id - at(kstart, lo as u64) as i64;
    lo as i64
}

#[inline]
fn kappa(fw: u64, rc: u64, k: i32, m: i32, i: i32, mask: u64) -> u64 {
    let (a, b) = ((fw >> (2 * i)) & mask, (rc >> (2 * (k - m - i))) & mask);
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn mini_hash(v: u64, magic: u64) -> u64 {
    v.wrapping_mul(0x517c_c1b7_2722_0a95) ^ magic
}

/// sshash's compute_minimizer and resolve_tie: the minimizer, its position in `pos`
#[inline]
fn minimizer(fw: u64, rc: u64, k: i32, m: i32, magic: u64, pos: &mut i32) -> u64 {
    let mask = (1u64 << (2 * m)) - 1;
    let mut mv = kappa(fw, rc, k, m, 0, mask);
    let mut mh = mini_hash(mv, magic);
    let (mut left, mut right, mut tie) = (0, 0, false);
    let mut i = 1;
    while i <= k - m {
        let v = kappa(fw, rc, k, m, i, mask);
        let h = mini_hash(v, magic);
        let (lt, eq) = (h < mh, h == mh);
        if lt {
            mh = h;
            mv = v;
            left = i;
        }
        if lt || eq {
            right = i;
        }
        tie = !lt && (tie || eq);
        i += 1;
    }
    *pos = left;
    if !tie {
        return mv;
    }
    let mut best = u64::MAX;
    let (mut lo, mut hi) = (left, left);
    let mut i = left;
    while i <= right {
        if mini_hash(kappa(fw, rc, k, m, i, mask), magic) == mh {
            let d = 2 * i - (k - m);
            let dist = (if d < 0 { -d } else { d }) as u64;
            if dist < best {
                best = dist;
                lo = i;
                hi = i;
            } else if dist == best {
                hi = i;
            }
        }
        i += 1;
    }
    *pos = if lo == hi || rc >= fw { lo } else { hi };
    mv
}

/// sshash's skew index takes buckets above 2^6 super-k-mers
const HEAVY_BUCKET: u32 = 64;

/// option B: piscem's sshash dictionary (minimizer → bucket → super-k-mer
/// positions, verified on the text); the unitig, -1, or -2 for a heavy
/// bucket, whose read goes to the CPU (`map_mate`)
#[inline]
unsafe fn locate_b(
    fw: u64,
    rc: u64,
    c: &Ctx,
    nk: &mut i64,
    cpos: &mut i64,
    fw_on: &mut bool,
) -> i64 {
    let (table, aux, words, prm) = (c.keys, c.aux, c.words, c.prm);
    let (k, m) = (at(prm, 0) as i32, at(prm, 5) as i32);
    let (cap, nu) = (at(prm, 1), at(prm, 2));
    let offs = aux.add(at(prm, 8) as usize);
    let keep = aux.add(at(prm, 9) as usize);
    let soff = words.add(at(prm, 10) as usize);
    let mut p = 0;
    let magic = at(prm, 6) as u64 | (at(prm, 7) as u64) << 32;
    let h = fmix64(minimizer(fw, rc, k, m, magic, &mut p));
    let mut s = (((h >> 32) * cap as u64) >> 32) as u32;
    let fp = if (h as u32) < 0xFFFF_FFFF {
        h as u32
    } else {
        0xFFFF_FFFE
    };
    let b = loop {
        let x = at(table, s as u64);
        if x == u64::MAX {
            return -1;
        }
        if (x >> 32) as u32 == fp {
            break x as u32;
        }
        s = if s + 1 == cap { 0 } else { s + 1 };
    };
    let (b0, b1) = (at(aux, b as u64), at(aux, b as u64 + 1));
    if b1.wrapping_sub(b0) > HEAVY_BUCKET {
        return -2;
    }
    let mut j = b0;
    while j < b1 {
        let pos = at(offs, j as u64) as u64;
        let mut t = 0;
        while t < 2 {
            let back = (if t == 0 { p } else { k - m - p }) as u64;
            t += 1;
            if pos < back {
                continue;
            }
            let kp = pos - back;
            let stored = word_at(words, kp, k);
            if stored == fw {
                *fw_on = true;
            } else if stored == rc {
                *fw_on = false;
            } else {
                continue;
            }
            let (mut lo, mut hi) = (0u32, nu);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if at(soff, mid as u64) <= kp {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            *nk = (at(soff, lo as u64 + 1) - at(soff, lo as u64)) as i64 - k as i64 + 1;
            *cpos = (kp - at(soff, lo as u64)) as i64;
            if *cpos >= *nk {
                continue;
            }
            if (at(keep, (lo / 32) as u64) >> (lo % 32)) & 1 == 0 {
                return -1;
            }
            return lo as i64;
        }
        j += 1;
    }
    -1
}

#[inline]
unsafe fn locate(fw: u64, rc: u64, c: &Ctx, nk: &mut i64, cpos: &mut i64, fw_on: &mut bool) -> i64 {
    if at(c.prm, 4) != 0 {
        locate_b(fw, rc, c, nk, cpos, fw_on)
    } else {
        locate_a(fw, rc, c, nk, cpos, fw_on)
    }
}

/// unitig `u`'s first base in `words`
#[inline]
unsafe fn unitig_base(u: u32, c: &Ctx) -> u64 {
    if at(c.prm, 4) != 0 {
        at(c.words, at(c.prm, 10).wrapping_add(u) as u64)
    } else {
        at(c.aux, u as u64) as u64 + u as u64 * (at(c.prm, 0) - 1) as u64
    }
}

/// `KmerTable::direct`
#[inline]
unsafe fn direct(it: &Iter, base: u64, fw_on: bool, cc: i64, c: &Ctx) -> bool {
    let want = word_at(c.words, base.wrapping_add(cc as u64), at(c.prm, 0) as i32);
    let fw = it.fw == want;
    (fw || it.rc == want) && fw == fw_on
}

/// Read `i`'s raw hits, into `hits` and `counts`: `map_mate` of `KMER_BODY`,
/// see there. `prm`: see `KmerTable::device`.
///
/// # Safety
/// The pointers are the buffers `KmerTable::device` lays out, `off[i + 1]`
/// is within `seq`, and `hits` and `counts` hold `prm[3]` hits of three words
/// and one word per read.
pub unsafe fn map_mate(
    i: u32,
    seq: *const u8,
    off: *const u32,
    keys: *const u64,
    vals: *const u32,
    aux: *const u32,
    words: *const u64,
    prm: *const u32,
    hits: *mut u32,
    counts: *mut u32,
) {
    let c = Ctx {
        keys,
        vals,
        aux,
        words,
        prm,
    };
    let r = seq.add(at(off, i as u64) as usize);
    let k = at(prm, 0) as i32;
    let hcap = at(prm, 3);
    let out = hits.add(i as usize * hcap as usize * 3);
    let count = counts.add(i as usize);
    let mut nh = 0u32;
    let mut last = -1;
    let mut it = Iter {
        pos: 0,
        last_inv: -1,
        len: (at(off, i as u64 + 1) - at(off, i as u64)) as i32,
        k,
        fw: 0,
        rc: 0,
    };
    find_next_valid(&mut it, r);
    if !exhausted(&it) {
        build_words(&mut it, r);
    }
    let mut walk_end = if at(prm, 11) == 0 { it.len } else { -1 };
    let mut phase = 0;
    // the anchor of a skip, and the lookup at its target
    let (mut backup, mut mid) = (it, it);
    let mut au = 0u32;
    let mut afw = false;
    let (mut acpos, mut u2, mut c2) = (0i64, -1i64, 0i64);
    let mut f2 = false;
    let mut skip = 0;
    loop {
        if phase == 0 {
            if exhausted(&it) {
                break;
            }
            if it.pos > walk_end {
                walk_end = -1;
            }
            if homopolymer(&it, r) {
                advance(&mut it, r);
                continue;
            }
        }
        let mut fw_on = false;
        let (mut nk, mut cpos) = (0i64, 0i64);
        let (qf, qr) = if phase == 2 {
            (mid.fw, mid.rc)
        } else {
            (it.fw, it.rc)
        };
        let u = locate(qf, qr, &c, &mut nk, &mut cpos, &mut fw_on);
        // a heavy bucket: the CPU maps this read, as it does one past `HITS_CAP`
        if u == -2 {
            *count = hcap + 1;
            return;
        }
        if phase == 1 {
            u2 = u;
            c2 = cpos;
            f2 = fw_on;
            if u == au as i64 && f2 == afw && (if afw { c2 > acpos } else { c2 < acpos }) {
                emit(out, &mut nh, &mut last, hcap, it.pos, au, f2, c2);
                advance(&mut it, r);
                phase = 0;
                continue;
            }
            if skip > 4 {
                mid = backup;
                advance_by(&mut mid, r, skip / 2);
                if !exhausted(&mid) {
                    phase = 2;
                    continue;
                }
            }
        } else if phase == 2 {
            let mut ok = false;
            if u >= 0 && u == au as i64 {
                emit(out, &mut nh, &mut last, hcap, mid.pos, au, fw_on, cpos);
                if u2 >= 0 {
                    emit(out, &mut nh, &mut last, hcap, it.pos, u2 as u32, f2, c2);
                }
                ok = true;
            } else if u >= 0 && u == u2 {
                emit(out, &mut nh, &mut last, hcap, it.pos, u2 as u32, f2, c2);
                ok = true;
            }
            if ok {
                advance(&mut it, r);
                phase = 0;
                continue;
            }
        }
        if phase != 0 {
            // neither the target nor halfway confirms the skip: walk to it
            let target = it.pos;
            it = backup;
            advance(&mut it, r);
            advance(&mut it, r);
            walk_end = target;
            phase = 0;
            continue;
        }
        if u < 0 {
            advance(&mut it, r);
            continue;
        }
        let lo = u as u32;
        let base = unitig_base(lo, &c);
        let pos = it.pos;
        if pos > last {
            emit(out, &mut nh, &mut last, hcap, pos, lo, fw_on, cpos);
        }
        let dir: i64 = if fw_on { 1 } else { -1 };
        if walk_end >= 0 {
            // `KmerTable::walk`
            let mut dist = if fw_on { nk - 1 - cpos } else { cpos };
            let mut ccur = cpos;
            let mut lpos = pos;
            let mut lcpos = cpos;
            let (mut lfw, mut ended) = (fw_on, false);
            while !exhausted(&it) && dist > 0 {
                let inc = advance(&mut it, r) as i64;
                dist -= inc;
                if dist < 0 {
                    break;
                }
                ccur += dir * inc;
                if exhausted(&it) {
                    break;
                }
                let want = word_at(words, base.wrapping_add(ccur as u64), k);
                if it.fw != want && it.rc != want {
                    break;
                }
                lfw = it.fw == want;
                lcpos += dir * inc;
                lpos = it.pos;
                ended = dist == 0;
            }
            if lpos > last {
                emit(out, &mut nh, &mut last, hcap, lpos, lo, lfw, lcpos);
            }
            if ended || it.pos == pos {
                advance(&mut it, r);
            }
            continue;
        }
        // `Permissive`: skip to the unitig's or the read's end
        let dc = if fw_on { nk - 1 - cpos } else { cpos };
        let dr = (it.len - k - pos) as i64;
        skip = (if dr < dc { dr } else { dc }) as i32;
        if skip <= 1 {
            advance(&mut it, r);
            continue;
        }
        backup = it;
        let nd = advance(&mut it, r);
        if exhausted(&it) {
            continue;
        }
        if nd < skip {
            if !direct(&it, base, fw_on, cpos + dir * nd as i64, &c) {
                continue;
            }
            it = backup;
        }
        let moved = advance_by(&mut it, r, skip);
        if exhausted(&it) {
            it = backup;
            advance(&mut it, r);
            walk_end = pos + skip;
            continue;
        }
        let cc = cpos + dir * skip as i64;
        if moved == skip && direct(&it, base, fw_on, cc, &c) {
            emit(out, &mut nh, &mut last, hcap, it.pos, lo, fw_on, cc);
            advance(&mut it, r);
            continue;
        }
        au = lo;
        afw = fw_on;
        acpos = cpos;
        phase = 1;
    }
    *count = nh;
}
