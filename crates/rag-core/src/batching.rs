//! Dynamic batching for ONNX inference: chunks are sorted by length and grouped
//! so that `batch_len x longest_chunk_tokens` stays under a token budget. Short
//! chunks get large batches, long chunks small ones; padding and peak memory
//! stay bounded.

use std::ops::Range;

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

/// Share of the video memory All-Index may fill; the rest is for the desktop
/// and other programs. Windows does not report an overfull GPU: it moves
/// memory to RAM until the whole PC stalls.
const VRAM_SHARE: f64 = 0.65;
/// GPU allocators round sizes up and keep freed blocks of earlier batch shapes.
const ALLOCATOR_FACTOR: u64 = 4;
/// Below this much per batch, one session is better than two.
const MIN_SHARED_BATCH: u64 = 600 << 20;
const MIN_BATCH: u64 = 128 << 20;
/// Assumed when the video memory can't be read.
pub const UNKNOWN_VRAM: u64 = 8 << 30;

/// Working memory for each batch when `sessions` copies of a model with
/// `weights` bytes share a GPU.
pub fn gpu_batch_limit(vram: u64, weights: u64, sessions: usize) -> u64 {
    let n = sessions.max(1) as u64;
    let usable = (vram as f64 * VRAM_SHARE) as u64;
    (usable.saturating_sub(weights * n) / n / ALLOCATOR_FACTOR).max(MIN_BATCH)
}

/// How many copies of the model fit next to useful batches.
pub fn gpu_sessions(vram: u64, weights: u64) -> usize {
    if gpu_batch_limit(vram, weights, GPU_WORKERS) >= MIN_SHARED_BATCH { GPU_WORKERS } else { 1 }
}

/// Group texts by their real token counts so that each group stays within
/// `limit` bytes. Returns indices into `tokens`, longest first.
pub fn fit_batches(tokens: &[usize], limit: u64, cost: impl Fn(usize, usize) -> u64) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..tokens.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(tokens[i]));
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match out.last_mut() {
            Some(g) if cost(g.len() + 1, tokens[g[0]]) <= limit => g.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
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

    #[test]
    fn models_and_batches_fit_the_gpu() {
        for vram in [4, 6, 8, 12, 16, 24] {
            // bge-m3 FP16 and FP32, jina-code FP16
            for weights in [GB * 113 / 100, GB * 227 / 100, GB / 3] {
                let n = gpu_sessions(vram * GB, weights);
                let limit = gpu_batch_limit(vram * GB, weights, n);
                let worst = (weights + limit * ALLOCATOR_FACTOR) * n as u64;
                // Only FP32 bge-m3 on 4 GB can't stay within the share: its weights alone are over half.
                let share = if vram == 4 && weights > 2 * GB { 0.75 } else { VRAM_SHARE };
                assert!(worst as f64 <= (vram * GB) as f64 * share, "{vram} GB, weights {weights}: {worst}");
            }
        }
        assert_eq!(gpu_sessions(16 * GB, GB * 113 / 100), 2);
        assert_eq!(gpu_sessions(8 * GB, GB * 113 / 100), 1);
    }

    #[test]
    fn dense_text_is_split_by_real_tokens() {
        let cost = |n, len| batch_bytes(n, len, 1024, 2);
        // Tables have twice the tokens of code with the same length.
        let tokens: Vec<usize> = (0..36).map(|i| if i % 2 == 0 { 1400 } else { 600 }).collect();
        let limit = 900 << 20;
        let groups = fit_batches(&tokens, limit, cost);
        assert!(groups.iter().all(|g| cost(g.len(), tokens[g[0]]) <= limit));
        let mut all: Vec<usize> = groups.concat();
        all.sort();
        assert_eq!(all, (0..36).collect::<Vec<_>>());
        // Too long for the limit: still embedded, alone.
        assert_eq!(fit_batches(&[8192, 8192], 1, cost).len(), 2);
        assert!(fit_batches(&[], limit, cost).is_empty());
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
