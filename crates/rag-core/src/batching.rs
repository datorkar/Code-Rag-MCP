//! Dynamic batching for ONNX inference: chunks are sorted by length and grouped
//! so that `batch_len x longest_chunk_tokens` stays under a token budget. Short
//! chunks get large batches, long chunks small ones; padding and peak memory
//! stay bounded.

use std::ops::Range;
use std::time::Duration;

/// Concurrent embedding sessions on GPU (overlap CPU tokenization with GPU work).
pub const GPU_WORKERS: usize = 2;

/// Rough token estimate for code (~3 chars/token), capped at the model's max length.
pub fn est_tokens(chars: usize, max_len: usize) -> usize {
    (chars / 3 + 8).min(max_len).max(1)
}

/// Attention memory grows with batch x length^2: this caps it relative to the
/// token budget (a batch of `budget` tokens at this length hits both limits).
pub const ATTN_REF_LEN: usize = 512;

/// End (exclusive) of the batch starting at `start`: grows while
/// `batch_len x longest` stays within `budget` **and**
/// `batch_len x longest^2` stays within `budget x ATTN_REF_LEN` (so batches of
/// long chunks shrink quadratically). Works for any order. Always >= start+1.
pub fn next_batch_end(tokens: &[usize], start: usize, budget: usize, max_batch: usize) -> usize {
    let max_batch = if max_batch == 0 { usize::MAX } else { max_batch };
    let attn_budget = budget.saturating_mul(ATTN_REF_LEN);
    let mut longest = tokens[start];
    let mut end = start + 1;
    while end < tokens.len() && end - start < max_batch {
        let l = longest.max(tokens[end]);
        let n = end - start + 1;
        if n * l > budget || n.saturating_mul(l).saturating_mul(l) > attn_budget {
            break;
        }
        longest = l;
        end += 1;
    }
    end.min(tokens.len())
}

/// Whole plan for a fixed budget (used by tests / diagnostics).
pub fn plan_batches(tokens: &[usize], budget: usize, max_batch: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let e = next_batch_end(tokens, i, budget, max_batch);
        out.push(i..e);
        i = e;
    }
    out
}

/// Total tokens in flight across all workers on GPU (split between them).
pub const GPU_TOKEN_BUDGET: usize = 65_536;
pub const CPU_TOKEN_BUDGET: usize = 8_192;

/// Working memory of one batch at its peak (`bytes`: 4 for FP32, 2 for FP16),
/// without the model weights. Fitted to measurements of bge-m3 and
/// jina-code: two attention matrices are alive at once in long batches, the
/// feed-forward layer decides in short ones.
pub fn batch_bytes(n: usize, len: usize, dim: usize, bytes: usize) -> u64 {
    let heads = (dim / 64).max(12);
    let per_token = (2 * heads * len + 8 * dim).max(19 * dim);
    (n * len * bytes) as u64 * per_token as u64
}

/// Share of the video memory All-Index may fill, the model included. Windows
/// does not report an overfull GPU: it moves memory to RAM until the whole PC
/// stalls.
const MAX_SHARE: f64 = 0.80;
/// Share of what other programs and the model leave free that batches may use.
const FREE_SHARE: f64 = 0.75;
/// Instead of both when the use by other programs is unknown.
const BLIND_SHARE: f64 = 0.65;
/// GPU allocators round sizes up and keep freed blocks of earlier batch shapes.
/// A cautious guess, replaced by a measured value ([`BatchSizer`]).
const ALLOCATOR_FACTOR: f64 = 4.0;
/// Below this much per batch, one session is better than two.
const MIN_SHARED_BATCH: u64 = 600 << 20;
const MIN_BATCH: u64 = 128 << 20;
/// Assumed when the video memory can't be read.
pub const UNKNOWN_VRAM: u64 = 8 << 30;

/// Video memory to share with other programs.
#[derive(Debug, Clone, Copy)]
pub struct Vram {
    pub total: u64,
    /// `None` if it can't be measured.
    pub others: Option<u64>,
}

impl Vram {
    /// What batches may use together when the model takes `model` bytes.
    fn working(&self, model: u64) -> u64 {
        let share = |bytes: u64, s: f64| (bytes as f64 * s) as u64;
        match self.others {
            Some(o) => share(self.total, MAX_SHARE)
                .saturating_sub(model)
                .min(share(self.total.saturating_sub(o).saturating_sub(model), FREE_SHARE)),
            None => share(self.total, BLIND_SHARE).saturating_sub(model),
        }
    }

    /// Working memory for each batch when `sessions` copies of the model
    /// (`model` bytes together) share the GPU.
    fn batch_limit(&self, model: u64, sessions: usize, factor: f64) -> u64 {
        ((self.working(model) / sessions.max(1) as u64) as f64 / factor) as u64
    }

    /// How many copies of a model with `weights` bytes fit next to useful batches.
    pub fn sessions(&self, weights: u64) -> usize {
        let shared = self.batch_limit(weights * GPU_WORKERS as u64, GPU_WORKERS, ALLOCATOR_FACTOR);
        if shared >= MIN_SHARED_BATCH { GPU_WORKERS } else { 1 }
    }
}

/// Sizes GPU batches while they run: from the memory that is free right now,
/// and from what earlier batches took compared to [`batch_bytes`].
#[derive(Debug, Clone)]
pub struct BatchSizer {
    /// Held by the loaded model copies.
    model: u64,
    /// Real memory per estimated byte, with a reserve.
    factor: f64,
    /// Largest estimate each session has run.
    largest: Vec<u64>,
    peak: u64,
    batches: usize,
    settled: bool,
}

impl BatchSizer {
    /// Reserve on top of the measured factor.
    const RESERVE: f64 = 1.25;
    /// Batches of each session before the measurement counts.
    const WARM_UP: usize = 3;

    /// `own`: held by this process now that the model is loaded, if known.
    pub fn new(weights: u64, sessions: usize, own: Option<u64>) -> Self {
        let expected = weights * sessions as u64;
        // A model that has been in use also holds memory of earlier batches.
        let model = own.map_or(expected, |o| o.min(expected / 5 * 6));
        Self { model, factor: ALLOCATOR_FACTOR, largest: vec![0; sessions], peak: 0, batches: 0, settled: false }
    }

    /// The same after the model was reloaded: what was learned stays valid.
    pub fn reloaded(&self, weights: u64, sessions: usize, own: Option<u64>) -> Self {
        Self { factor: self.factor, ..Self::new(weights, sessions, own) }
    }

    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Whether the factor has been measured, so limits stay about the same.
    pub fn settled(&self) -> bool {
        self.settled
    }

    /// Working memory for the next batch.
    pub fn limit(&self, vram: Vram) -> u64 {
        vram.batch_limit(self.model, self.largest.len(), self.factor).max(MIN_BATCH)
    }

    /// Most this process should hold.
    pub fn allowance(&self, vram: Vram) -> u64 {
        self.model + vram.working(self.model)
    }

    /// Whether a reload would free memory that other programs need by now:
    /// allocators don't give memory of finished batches back.
    pub fn should_release(&self, vram: Vram, own: u64) -> bool {
        own > self.allowance(vram) / 10 * 11 && own.saturating_sub(self.model) > MIN_SHARED_BATCH
    }

    /// What this process holds while batches run.
    pub fn sample(&mut self, own: u64) {
        self.peak = self.peak.max(own);
    }

    /// A session finished a batch estimated at `bytes`.
    pub fn finished(&mut self, session: usize, bytes: u64) {
        self.largest[session] = self.largest[session].max(bytes);
        self.batches += 1;
        let used = self.peak.saturating_sub(self.model);
        if used == 0 {
            return; // not measured
        }
        let target = (used as f64 / self.largest.iter().sum::<u64>().max(1) as f64 * Self::RESERVE).clamp(1.5, 8.0);
        let ready = self.batches >= Self::WARM_UP * self.largest.len() && self.largest.iter().all(|&b| b > 0);
        if target > self.factor && ready {
            self.factor = target;
        } else if ready {
            // In steps, so every larger size is measured before the next one.
            self.factor = target.max(self.factor / 1.1);
        }
        self.settled = ready && self.factor <= target * 1.01;
    }
}

/// How many texts, given by their real token counts from long to short, make up
/// the next batch: within the token budget and `limit` bytes. At least one.
pub fn take_batch(tokens: &[usize], budget: usize, max_batch: usize, limit: u64, cost: impl Fn(usize, usize) -> u64) -> usize {
    let n = next_batch_end(tokens, 0, budget, max_batch);
    (1..=n).rev().find(|&n| cost(n, tokens[0]) <= limit).unwrap_or(1)
}

/// Raises the token budget as long as that makes a GPU faster: how much it
/// takes to keep one busy differs a lot between GPUs and models.
#[derive(Debug)]
pub struct BudgetTuner {
    budget: usize,
    max: usize,
    /// Budget and tokens per second before the current try.
    best: Option<(usize, f64)>,
    done: bool,
    skip: usize,
    started: Option<Duration>,
    tokens: usize,
    batches: usize,
    secs: f64,
}

impl BudgetTuner {
    const GAIN: f64 = 1.03;
    /// Longer batches would make the desktop stutter.
    const MAX_BATCH_SECS: f64 = 1.0;
    const WINDOW: Duration = Duration::from_secs(8);
    const MIN_BATCHES: usize = 10;

    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            max: budget * 4,
            best: None,
            done: false,
            skip: 0,
            started: None,
            tokens: 0,
            batches: 0,
            secs: 0.0,
        }
    }

    /// A batch of `tokens` was finished at `now` (since any fixed moment) after
    /// `secs`, shared with the batches of `copies - 1` other sessions, as they
    /// take turns on the GPU. `budget` is the one in use, which running out of memory lowers.
    /// Returns a new one to use.
    pub fn finished(&mut self, now: Duration, tokens: usize, secs: f64, copies: usize, budget: usize) -> Option<usize> {
        if self.done || budget != self.budget {
            self.done = true;
            return None;
        }
        // Batches of the previous budget are still coming in.
        if self.skip > 0 {
            self.skip -= 1;
            return None;
        }
        let Some(started) = self.started else {
            self.started = Some(now);
            return None;
        };
        self.tokens += tokens;
        self.batches += 1;
        self.secs += secs / copies.max(1) as f64;
        let time = now.saturating_sub(started);
        if time < Self::WINDOW || self.batches < Self::MIN_BATCHES {
            return None;
        }
        let rate = self.tokens as f64 / time.as_secs_f64();
        let batch_secs = self.secs / self.batches as f64;
        (self.started, self.tokens, self.batches, self.secs, self.skip) = (None, 0, 0, 0.0, GPU_WORKERS);
        tracing::info!("token budget {}: {rate:.0} tokens/s, {batch_secs:.2}s per batch", self.budget);
        if let Some((before, best)) = self.best {
            if rate < best * Self::GAIN {
                (self.budget, self.done) = (before, true);
                return Some(before);
            }
        }
        let next = self.budget * 3 / 2;
        if next > self.max || batch_secs * 1.5 > Self::MAX_BATCH_SECS {
            self.done = true;
            return None;
        }
        self.best = Some((self.budget, rate));
        self.budget = next;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    /// Peaks measured with ONNX Runtime (FP32, no arena), in MB.
    #[test]
    fn batch_memory_covers_the_measurements() {
        for (dim, n, len, mb) in [
            (1024, 4, 674, 255),
            (1024, 8, 674, 508),
            (1024, 4, 1348, 978),
            (1024, 16, 256, 218),
            (1024, 64, 128, 436),
            (768, 8, 674, 420),
            (768, 4, 1348, 813),
            (768, 64, 128, 477),
        ] {
            let est = batch_bytes(n, len, dim, 4) / 1_000_000;
            assert!(est >= mb && est < mb * 3 / 2, "dim {dim}, {n}x{len}: {est} MB, measured {mb} MB");
        }
    }

    fn vram(total: u64, others: impl Into<Option<u64>>) -> Vram {
        Vram { total: total * GB, others: others.into().map(|o| o * GB) }
    }

    #[test]
    fn models_and_batches_fit_the_gpu() {
        for total in [4, 6, 8, 12, 16, 24] {
            for others in [None, Some(0), Some(1), Some(total / 2)] {
                let v = vram(total, others);
                // bge-m3 FP16 and FP32, jina-code FP16
                for weights in [GB * 113 / 100, GB * 227 / 100, GB / 3] {
                    let n = v.sessions(weights);
                    let s = BatchSizer::new(weights, n, None);
                    let worst = weights * n as u64 + (s.limit(v) as f64 * ALLOCATOR_FACTOR) as u64 * n as u64;
                    // Hopeless cases still get the smallest batch.
                    if v.working(weights * n as u64) < MIN_BATCH * 4 * n as u64 {
                        assert_eq!((n, s.limit(v)), (1, MIN_BATCH));
                        continue;
                    }
                    let share = if others.is_some() { MAX_SHARE } else { BLIND_SHARE };
                    assert!(worst as f64 <= v.total as f64 * share, "{v:?}, weights {weights}: {worst}");
                    assert!(worst + others.unwrap_or(0) * GB <= v.total, "{v:?}, weights {weights}: {worst}");
                }
            }
        }
        let m3 = GB * 113 / 100;
        assert_eq!((vram(16, None).sessions(m3), vram(8, None).sessions(m3)), (2, 1));
        assert_eq!((vram(16, 1).sessions(m3), vram(16, 12).sessions(m3)), (2, 1));
    }

    #[test]
    fn batches_follow_the_free_memory() {
        let s = BatchSizer::new(GB, 2, Some(2 * GB));
        // 75% of what is free, but never more than 80% of the card in total.
        assert_eq!(s.allowance(vram(16, 6)) / GB, 2 + 6);
        let big = BatchSizer::new(5 * GB, 1, Some(5 * GB));
        assert_eq!(big.allowance(vram(16, 0)), (16.0 * GB as f64 * 0.8) as u64);
        assert!(s.limit(vram(16, 8)) < s.limit(vram(16, 1)));
        assert_eq!(s.limit(vram(16, 16)), MIN_BATCH);
        // Another program needs the memory that finished batches left behind.
        assert!(!s.should_release(vram(16, 1), 9 * GB));
        assert!(s.should_release(vram(16, 10), 9 * GB));
        assert!(!s.should_release(vram(16, 14), 2 * GB + GB / 2), "only the model is left");
    }

    #[test]
    fn the_margin_is_measured() {
        let batch = 500 << 20;
        let run = |real: f64, n: usize| {
            let mut s = BatchSizer::new(GB, 2, Some(2 * GB));
            for i in 0..n {
                s.sample(2 * GB + (2.0 * batch as f64 * real) as u64);
                s.finished(i % 2, batch);
            }
            s.factor()
        };
        assert_eq!(run(2.0, 5), ALLOCATOR_FACTOR, "too early");
        assert!(run(2.0, 7) > 3.0, "in steps");
        assert!((run(2.0, 100) - 2.5).abs() < 0.01);
        assert_eq!(run(1.0, 100), 1.5, "some margin stays");
        assert!((run(5.0, 6) - 6.25).abs() < 0.01, "a larger one counts at once");
        // Nothing measured: the guess stays.
        let mut s = BatchSizer::new(GB, 1, None);
        (0..50).for_each(|_| s.finished(0, batch));
        assert_eq!(s.factor(), ALLOCATOR_FACTOR);
        // Memory left over from an earlier run is not taken for the model.
        assert_eq!(BatchSizer::new(GB, 1, Some(9 * GB)).model, GB / 5 * 6);
    }

    #[test]
    fn batches_are_filled_up_to_the_limit() {
        let cost = |n, len| batch_bytes(n, len, 1024, 2);
        let limit = 900 << 20;
        // Tables have twice the tokens of code with the same length.
        let mut left: Vec<usize> = (0..200).map(|i| if i % 2 == 0 { 1400 } else { 600 }).collect();
        left.sort_by_key(|&t| std::cmp::Reverse(t));
        while !left.is_empty() {
            let n = take_batch(&left, 65_536, 0, limit, cost);
            assert!(cost(n, left[0]) <= limit);
            let more = n < left.len() && cost(n + 1, left[0]) <= limit;
            assert!(!more || next_batch_end(&left, 0, 65_536, 0) == n, "room for more");
            left.drain(..n);
        }
        // Too long for the limit: still embedded, alone.
        assert_eq!(take_batch(&[8192, 8192], 65_536, 0, 1, cost), 1);
    }

    #[test]
    fn budget_grows_while_it_pays_off() {
        // A GPU that is fully busy from `full` tokens per batch on.
        let tune = |full: f64, secs: f64| {
            let (mut budget, mut now) = (1000, 0.0);
            let mut t = BudgetTuner::new(budget);
            for _ in 0..2000 {
                let took = secs * (budget as f64 / 1000.0).max(full / 1000.0);
                now += took;
                budget = t.finished(Duration::from_secs_f64(now), budget, took, 1, budget).unwrap_or(budget);
            }
            budget
        };
        assert_eq!(tune(500.0, 0.1), 1000, "no gain");
        assert_eq!(tune(2000.0, 0.1), 2250);
        assert_eq!(tune(1e9, 1e-7), 3375, "at most four times");
        assert_eq!(tune(1e6, 1e-3), 1000, "batches would take too long");
        // An RTX 4080 with bge-m3: 1.05 s per batch, as two copies take turns.
        let (mut budget, mut now) = (32_768, 0.0);
        let mut t = BudgetTuner::new(budget);
        for _ in 0..200 {
            let gpu = 0.52 * (budget as f64 / 32_768.0).powf(0.8);
            now += gpu;
            budget = t.finished(Duration::from_secs_f64(now), budget, gpu * 2.0, 2, budget).unwrap_or(budget);
        }
        assert_eq!(budget, 49_152, "waiting for the other copy doesn't count");
        // Lowered after an out-of-memory: hands off.
        let mut t = BudgetTuner::new(1000);
        assert_eq!(t.finished(Duration::ZERO, 1, 0.1, 1, 500), None);
        assert!(t.done);
    }

    #[test]
    fn short_chunks_get_big_batches_long_ones_small() {
        let mut t = vec![100; 300];
        t.extend(vec![1000; 40]);
        let b = plan_batches(&t, 32_768, 0);
        assert_eq!(b[0], 0..300); // 300 short chunks fit in one batch (300*100 <= 32768)
        // long chunks (1000 tokens, past the 512 reference length): quadratic cap
        // -> 32768*512 / 1000^2 = 16 per batch
        assert!(b[1..].iter().all(|r| r.len() <= 16));
        assert_eq!(b.iter().map(|r| r.len()).sum::<usize>(), 340);
        // cap respected
        assert!(plan_batches(&t, 32_768, 16).iter().all(|r| r.len() <= 16));
        // longest-first order gives the same batch sizes, mirrored
        let mut d = t.clone();
        d.reverse();
        let bd = plan_batches(&d, 32_768, 0);
        assert!(bd[..bd.len() - 1].iter().all(|r| r.len() <= 16));
        assert_eq!(bd.iter().map(|r| r.len()).sum::<usize>(), 340);
        // a single over-budget chunk still forms its own batch
        assert_eq!(plan_batches(&[50_000], 32_768, 0), vec![0..1]);
        assert!(plan_batches(&[], 10, 0).is_empty());
    }
}
