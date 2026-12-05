#[allow(unused_imports)]
use crate::algebra::blas::{dot_conj, nrm2};
#[allow(unused_imports)]
use crate::algebra::prelude::*;
use crate::matrix::sparse::CsrMatrix;

#[derive(Clone, Debug)]
pub struct Strength {
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
}

impl Strength {
    pub fn from_csr<T: KrystScalar<Real = f64>>(
        a: &CsrMatrix<T>,
        theta: f64,
        normalize: bool,
    ) -> Self {
        strength_csr(a, theta, normalize)
    }

    /// Optional per-row cap: keep the first `k` columns in ascending column order.
    pub fn capped(&self, k: usize) -> Strength {
        if k == 0 {
            return self.clone();
        }
        let n = self.row_ptr.len() - 1;
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        let mut col_idx = Vec::with_capacity(self.col_idx.len());
        for i in 0..n {
            let rs = self.row_ptr[i];
            let re = self.row_ptr[i + 1];
            let take = (re - rs).min(k);
            col_idx.extend_from_slice(&self.col_idx[rs..rs + take]);
            row_ptr.push(col_idx.len());
        }
        Strength { row_ptr, col_idx }
    }

    /// Symmetrize the strength graph treating it as undirected.
    pub fn symmetrize(&self) -> Strength {
        let n = self.row_ptr.len() - 1;
        let mut deg = vec![0usize; n];
        for i in 0..n {
            for &j in &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]] {
                deg[i] += 1;
                deg[j] += 1;
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        for i in 0..n {
            row_ptr.push(row_ptr[i] + deg[i]);
        }
        let mut col_idx = vec![usize::MAX; row_ptr[n]];
        let mut next = vec![0usize; n];
        for i in 0..n {
            next[i] = row_ptr[i];
        }
        for i in 0..n {
            for &j in &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]] {
                let pi = next[i];
                col_idx[pi] = j;
                next[i] += 1;
                let pj = next[j];
                col_idx[pj] = i;
                next[j] += 1;
            }
        }
        // Sort each row, then drop duplicates with one compaction pass over
        // the whole array: O(nnz log(row length)) in total. Removing them row
        // by row with `drain`, and shifting every later row pointer, costs
        // O(n) per row, so O(n^2) for the graph.
        let mut write = 0usize;
        let mut rs = 0usize;
        for i in 0..n {
            // `row_ptr[i + 1]` still holds the end of row i before compaction.
            let re = row_ptr[i + 1];
            col_idx[rs..re].sort_unstable();
            row_ptr[i] = write;
            let mut last = None;
            for idx in rs..re {
                let v = col_idx[idx];
                if Some(v) != last {
                    col_idx[write] = v;
                    write += 1;
                    last = Some(v);
                }
            }
            rs = re;
        }
        row_ptr[n] = write;
        col_idx.truncate(write);
        Strength { row_ptr, col_idx }
    }
}

#[cfg(test)]
mod symmetrize_tests {
    use super::Strength;

    /// The undirected graph of `s`, built from sorted sets: the definition
    /// `symmetrize` must match.
    fn reference(s: &Strength) -> Strength {
        let n = s.row_ptr.len() - 1;
        let mut rows = vec![std::collections::BTreeSet::new(); n];
        for i in 0..n {
            for &j in &s.col_idx[s.row_ptr[i]..s.row_ptr[i + 1]] {
                rows[i].insert(j);
                rows[j].insert(i);
            }
        }
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        for row in rows {
            col_idx.extend(row);
            row_ptr.push(col_idx.len());
        }
        Strength { row_ptr, col_idx }
    }

    /// A directed graph on `n` nodes from a fixed linear congruential
    /// sequence: up to `max_deg` targets per row, duplicates allowed.
    fn pseudo_random(n: usize, max_deg: usize, seed: u64) -> Strength {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        for _ in 0..n {
            for _ in 0..next() % (max_deg + 1) {
                col_idx.push(next() % n);
            }
            row_ptr.push(col_idx.len());
        }
        Strength { row_ptr, col_idx }
    }

    fn assert_same(s: &Strength) {
        let got = s.symmetrize();
        let want = reference(s);
        assert_eq!(got.row_ptr, want.row_ptr);
        assert_eq!(got.col_idx, want.col_idx);
    }

    #[test]
    fn matches_the_definition_on_small_graphs() {
        // One-way edges, both-way edges (duplicates after mirroring), a
        // self loop, an empty row, and a repeated target.
        assert_same(&Strength {
            row_ptr: vec![0, 2, 3, 3, 6],
            col_idx: vec![1, 3, 0, 3, 2, 2],
        });
        // No edges at all, and no rows.
        assert_same(&Strength {
            row_ptr: vec![0, 0, 0],
            col_idx: vec![],
        });
        assert_same(&Strength {
            row_ptr: vec![0],
            col_idx: vec![],
        });
    }

    #[test]
    fn matches_the_definition_on_pseudo_random_graphs() {
        for (n, max_deg, seed) in [(1, 3, 1), (7, 2, 2), (50, 6, 3), (300, 9, 4)] {
            assert_same(&pseudo_random(n, max_deg, seed));
        }
    }

    #[test]
    fn rows_are_sorted_without_duplicates_and_mirrored() {
        let s = pseudo_random(200, 8, 5).symmetrize();
        let n = s.row_ptr.len() - 1;
        assert_eq!(s.row_ptr[n], s.col_idx.len());
        for i in 0..n {
            let row = &s.col_idx[s.row_ptr[i]..s.row_ptr[i + 1]];
            assert!(row.windows(2).all(|w| w[0] < w[1]));
            for &j in row {
                let other = &s.col_idx[s.row_ptr[j]..s.row_ptr[j + 1]];
                assert!(other.binary_search(&i).is_ok());
            }
        }
    }
}

pub fn strength_csr<T: KrystScalar<Real = f64>>(
    a: &CsrMatrix<T>,
    theta: f64,
    normalize: bool,
) -> Strength {
    let n = a.nrows();
    let rp = a.row_ptr();
    let cj = a.col_idx();
    let vv = a.values();

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;

        let rows: Vec<Vec<usize>> = if normalize {
            let diag: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let rs = rp[i];
                    let re = rp[i + 1];
                    for p in rs..re {
                        if cj[p] == i {
                            return vv[p].abs();
                        }
                    }
                    0.0
                })
                .collect();

            (0..n)
                .into_par_iter()
                .map(|i| {
                    let rs = rp[i];
                    let re = rp[i + 1];
                    let mut row = Vec::new();
                    for p in rs..re {
                        let j = cj[p];
                        if j == i {
                            continue;
                        }
                        let denom = (diag[i] * diag[j]).sqrt();
                        if denom > 0.0 && vv[p].abs() / denom >= theta {
                            row.push(j);
                        }
                    }
                    row
                })
                .collect()
        } else {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let rs = rp[i];
                    let re = rp[i + 1];
                    let mut max_off = 0.0f64;
                    for p in rs..re {
                        let j = cj[p];
                        if j != i {
                            max_off = max_off.max(vv[p].abs());
                        }
                    }
                    let thr = theta * max_off;
                    let mut row = Vec::new();
                    for p in rs..re {
                        let j = cj[p];
                        if j != i && vv[p].abs() >= thr {
                            row.push(j);
                        }
                    }
                    row
                })
                .collect()
        };

        let nnz: usize = rows.iter().map(Vec::len).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        row_ptr.push(0);
        for row in rows {
            col_idx.extend_from_slice(&row);
            row_ptr.push(col_idx.len());
        }
        return Strength { row_ptr, col_idx };
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx: Vec<usize> = Vec::with_capacity(a.nnz());
        row_ptr.push(0);

        if normalize {
            // |a_ij| / sqrt(|a_ii||a_jj|)
            let mut diag = vec![0.0f64; n];
            for i in 0..n {
                let rs = rp[i];
                let re = rp[i + 1];
                let mut aii = 0.0;
                for p in rs..re {
                    if cj[p] == i {
                        aii = vv[p].abs();
                        break;
                    }
                }
                diag[i] = aii;
            }
            for i in 0..n {
                let rs = rp[i];
                let re = rp[i + 1];
                let mut count = 0usize;
                for p in rs..re {
                    let j = cj[p];
                    if j == i {
                        continue;
                    }
                    let denom = (diag[i] * diag[j]).sqrt();
                    if denom > 0.0 {
                        let s = vv[p].abs() / denom;
                        if s >= theta {
                            col_idx.push(j);
                            count += 1;
                        }
                    }
                }
                row_ptr.push(row_ptr.last().unwrap() + count);
            }
        } else {
            // |a_ij| >= theta * max_off_i
            for i in 0..n {
                let rs = rp[i];
                let re = rp[i + 1];
                let mut max_off = 0.0f64;
                for p in rs..re {
                    let j = cj[p];
                    if j != i {
                        max_off = max_off.max(vv[p].abs());
                    }
                }
                let thr = theta * max_off;
                let mut count = 0usize;
                for p in rs..re {
                    let j = cj[p];
                    if j != i && vv[p].abs() >= thr {
                        col_idx.push(j);
                        count += 1;
                    }
                }
                row_ptr.push(row_ptr.last().unwrap() + count);
            }
        }

        Strength { row_ptr, col_idx }
    }
}
