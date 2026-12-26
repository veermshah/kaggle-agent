//! Hash table of every value one instruction away from the value set, with the number of ways to get it.
//!
//! Linear probing with a separate byte of tag per slot: almost every query of the rebuild search misses, and a miss
//! usually costs one read of a table small enough for the L2 cache.

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    cnt: u32,
    pos: u32,
}

pub struct PairTable {
    bits: u32,
    mask: usize,
    tag: Vec<u8>,
    ent: Vec<Entry>,
    /// Eight bits per slot, set for every key (and for some former keys until `refresh`). Nearly all queries end here.
    bits8: Vec<u64>,
    pub used: usize,
    /// Values with at least two relations to the set: the candidates for a swap.
    pub cand: Vec<u64>,
}

#[inline(always)]
pub fn hash(v: u64) -> u64 {
    v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

impl PairTable {
    pub fn new(bits: u32) -> Self {
        let n = 1usize << bits;
        PairTable { bits, mask: n - 1, tag: vec![0; n], ent: vec![Entry::default(); n], bits8: vec![0; n / 8], used: 0, cand: vec![] }
    }
    #[inline(always)]
    fn home(&self, h: u64) -> usize {
        (h >> (64 - self.bits)) as usize
    }
    #[inline(always)]
    fn tag_of(&self, h: u64) -> u8 {
        (h >> (56 - self.bits)) as u8 | 1
    }
    #[inline(always)]
    pub fn count(&self, v: u64) -> u32 {
        let h = hash(v);
        let (mut i, t) = (self.home(h), self.tag_of(h));
        // SAFETY: `i` is always masked to the table size.
        unsafe {
            loop {
                let g = *self.tag.get_unchecked(i);
                if g == 0 {
                    return 0;
                }
                if g == t {
                    let e = self.ent.get_unchecked(i);
                    if e.key == v {
                        return e.cnt;
                    }
                }
                i = (i + 1) & self.mask;
            }
        }
    }
    #[inline(always)]
    pub fn maybe(&self, h: u64) -> bool {
        let b = h >> (61 - self.bits);
        // SAFETY: `b` has `bits + 3` bits.
        unsafe { *self.bits8.get_unchecked((b >> 6) as usize) >> (b & 63) & 1 == 1 }
    }
    #[inline(always)]
    pub fn has(&self, v: u64) -> bool {
        self.maybe(hash(v)) && self.count(v) > 0
    }
    #[inline(always)]
    fn mark(&mut self, h: u64) {
        let b = h >> (61 - self.bits);
        self.bits8[(b >> 6) as usize] |= 1 << (b & 63);
    }
    /// Forgets the former keys.
    pub fn refresh(&mut self) {
        self.bits8.fill(0);
        for i in 0..self.tag.len() {
            if self.tag[i] != 0 {
                self.mark(hash(self.ent[i].key));
            }
        }
    }
    pub fn for_each(&self, mut f: impl FnMut(u64)) {
        for (t, e) in self.tag.iter().zip(&self.ent) {
            if *t != 0 {
                f(e.key);
            }
        }
    }
    #[inline]
    fn prefetch_key(&self, v: u64) {
        let i = self.home(hash(v));
        // SAFETY: in range; prefetching never faults.
        unsafe {
            prefetch(self.tag.as_ptr().add(i));
            prefetch(self.ent.as_ptr().add(i));
        }
    }
    #[inline]
    fn find(&self, v: u64) -> (usize, bool) {
        let h = hash(v);
        let (mut i, t) = (self.home(h), self.tag_of(h));
        loop {
            let g = self.tag[i];
            if g == 0 {
                return (i, false);
            }
            if g == t && self.ent[i].key == v {
                return (i, true);
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline]
    fn inc(&mut self, v: u64) {
        let (i, found) = self.find(v);
        if !found {
            let h = hash(v);
            self.tag[i] = self.tag_of(h);
            self.ent[i] = Entry { key: v, cnt: 1, pos: 0 };
            self.mark(h);
            self.used += 1;
            return;
        }
        self.ent[i].cnt += 1;
        if self.ent[i].cnt == 2 {
            self.ent[i].pos = self.cand.len() as u32;
            self.cand.push(v);
        }
    }
    #[inline]
    fn dec(&mut self, v: u64) {
        let (i, found) = self.find(v);
        debug_assert!(found);
        self.ent[i].cnt -= 1;
        match self.ent[i].cnt {
            1 => {
                let p = self.ent[i].pos as usize;
                let last = self.cand.pop().unwrap();
                if last != v {
                    self.cand[p] = last;
                    let (j, _) = self.find(last);
                    self.ent[j].pos = p as u32;
                }
            }
            0 => self.erase(i),
            _ => {}
        }
    }
    fn erase(&mut self, mut i: usize) {
        self.used -= 1;
        let mut j = i;
        loop {
            j = (j + 1) & self.mask;
            if self.tag[j] == 0 {
                break;
            }
            let k = self.home(hash(self.ent[j].key));
            if (j.wrapping_sub(k) & self.mask) >= (j.wrapping_sub(i) & self.mask) {
                self.tag[i] = self.tag[j];
                self.ent[i] = self.ent[j];
                i = j;
            }
        }
        self.tag[i] = 0;
    }
    pub fn add_all(&mut self, keys: &[u64]) {
        for (n, &k) in keys.iter().enumerate() {
            if let Some(&f) = keys.get(n + 12) {
                self.prefetch_key(f);
            }
            self.inc(k);
        }
        if self.used * 5 > self.mask * 2 {
            self.grow();
        }
    }
    pub fn remove_all(&mut self, keys: &[u64]) {
        for (n, &k) in keys.iter().enumerate() {
            if let Some(&f) = keys.get(n + 12) {
                self.prefetch_key(f);
            }
            self.dec(k);
        }
    }
    fn grow(&mut self) {
        let mut t = PairTable::new(self.bits + 1);
        for i in 0..=self.mask {
            if self.tag[i] != 0 {
                let e = self.ent[i];
                let (j, _) = t.find(e.key);
                t.tag[j] = t.tag_of(hash(e.key));
                t.ent[j] = e;
            }
        }
        t.refresh();
        t.used = self.used;
        t.cand = std::mem::take(&mut self.cand);
        *self = t;
    }
}
