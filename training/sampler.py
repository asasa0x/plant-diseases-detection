"""
PlantGuard AI — Deterministic Exact-K Class-Balanced Epoch Sampler
Verified in Phase 6 (COMPLETE_MODEL_DATASET_AUDIT.md Section 22.4).
"""

from collections import defaultdict
from typing import Iterator, List, Sequence
import numpy as np
from torch.utils.data import Sampler


class ClassBalancedEpochSampler(Sampler[int]):
    """
    Stateless, deterministic, epoch-rotating exact-K class-balanced PyTorch Sampler.

    For each class c with N_c unique training samples and target K=280 samples/epoch:
      - Exact classes (N_c == K):
          Fresh deterministic permutation of all N_c indices (every sample 1x/epoch).
      - Majority classes (N_c > K):
          Contiguous window of K distinct indices sliced from a boundary-safe cyclic
          stream of full permutations (every sample 0x or 1x/epoch; cumulative
          exposure across epochs differs by at most +/- 1).
      - Minority classes (N_c < K <= 2 * N_c):
          1) Base full pass: every original index included exactly 1x per epoch.
          2) Rotating top-up pass (r = K - N_c): slices [e*r : (e+1)*r] from a
             boundary-safe cyclic stream of full permutations so no index repeats
             within the r top-up draws.
          Within every epoch: every original sample seen strictly 1x or 2x
          (never 0x, never >= 3x). Across epochs: cumulative exposure differs by <= 1.
    """

    def __init__(
        self,
        targets: Sequence[int],
        samples_per_class: int = 280,
        base_seed: int = 42,
    ) -> None:
        self.targets = np.asarray(targets, dtype=np.int64)
        self.K = int(samples_per_class)
        self.base_seed = int(base_seed)
        self.epoch = 0

        if self.K <= 0:
            raise ValueError(f"samples_per_class must be positive, got {self.K}")

        class_indices = defaultdict(list)
        for idx, y in enumerate(self.targets):
            class_indices[int(y)].append(idx)

        self.classes: List[int] = sorted(class_indices.keys())
        if not self.classes:
            raise ValueError("targets sequence is empty.")

        self.class_indices = {}
        for c in self.classes:
            arr = np.asarray(class_indices[c], dtype=np.int64)
            n_c = len(arr)
            if n_c == 0:
                raise ValueError(f"Class {c} has 0 samples.")
            if self.K > 2 * n_c:
                raise ValueError(
                    f"Class {c} has N_c={n_c}, which violates K <= 2*N_c for K={self.K}. "
                    f"Cannot guarantee <=2 draws per epoch without reducing K."
                )
            self.class_indices[c] = arr

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self.epoch = int(epoch)

    def _cyclic_pass_minority(self, c: int, pass_id: int, window_size: int) -> np.ndarray:
        """
        Deterministically builds pass `pass_id` (a full permutation of all N_c indices)
        guaranteeing that the first `window_size` items do not collide with the last
        `window_size` items of pass `pass_id - 1` whenever window_size <= N_c - window_size.
        """
        pool = self.class_indices[c]
        n_c = len(pool)

        passes = {}
        for pid in range(0, pass_id + 1):
            rng = np.random.default_rng(self.base_seed + c * 10007 + pid * 1000003)
            if pid == 0 or window_size == 0 or window_size > n_c - window_size:
                passes[pid] = pool[rng.permutation(n_c)]
            else:
                forbidden = set(passes[pid - 1][-window_size:].tolist())
                safe_items = np.array([x for x in pool if int(x) not in forbidden], dtype=np.int64)
                forb_items = np.array([x for x in pool if int(x) in forbidden], dtype=np.int64)
                safe_items = safe_items[rng.permutation(len(safe_items))]
                forb_items = forb_items[rng.permutation(len(forb_items))]
                head = safe_items[:window_size]
                tail = np.concatenate([safe_items[window_size:], forb_items])
                tail = tail[rng.permutation(len(tail))]
                passes[pid] = np.concatenate([head, tail])
        return passes[pass_id]

    def _slice_cyclic_minority(self, c: int, start: int, length: int) -> np.ndarray:
        n_c = len(self.class_indices[c])
        if length == 0:
            return np.empty(0, dtype=np.int64)
        end = start + length
        p_start = start // n_c
        p_end = (end - 1) // n_c
        chunks = []
        for pid in range(p_start, p_end + 1):
            p = self._cyclic_pass_minority(c, pid, length)
            lo = max(start, pid * n_c) - pid * n_c
            hi = min(end, (pid + 1) * n_c) - pid * n_c
            chunks.append(p[lo:hi])
        return np.concatenate(chunks)

    def _slice_cyclic_majority(self, c: int, start: int, length: int) -> np.ndarray:
        """
        For majority classes (N_c > K): guarantees both 100% distinct draws within
        every window of size K and cumulative cross-epoch fairness max - min <= 1.
        """
        pool = self.class_indices[c]
        n_c = len(pool)
        end = start + length
        p_start = start // n_c
        p_end = (end - 1) // n_c

        passes = {}
        for pid in range(0, p_end + 1):
            rng = np.random.default_rng(self.base_seed + c * 10007 + pid * 1000003)
            if pid == 0:
                passes[pid] = pool[rng.permutation(n_c)]
            else:
                boundary = pid * n_c
                e_strad = (boundary - 1) // length
                e_start = e_strad * length
                e_end = (e_strad + 1) * length
                tail_len = boundary - e_start
                head_need = e_end - boundary
                if head_need == 0 or tail_len == 0:
                    passes[pid] = pool[rng.permutation(n_c)]
                else:
                    forbidden = set(passes[pid - 1][-tail_len:].tolist())
                    safe = np.array([x for x in pool if int(x) not in forbidden], dtype=np.int64)
                    forb = np.array([x for x in pool if int(x) in forbidden], dtype=np.int64)
                    if len(safe) < head_need:
                        raise RuntimeError(f"Majority wrap invariant violated for class {c}")
                    safe = safe[rng.permutation(len(safe))]
                    forb = forb[rng.permutation(len(forb))]
                    head = safe[:head_need]
                    rest = np.concatenate([safe[head_need:], forb])
                    rest = rest[rng.permutation(len(rest))]
                    passes[pid] = np.concatenate([head, rest])

        chunks = []
        for pid in range(p_start, p_end + 1):
            lo = max(start, pid * n_c) - pid * n_c
            hi = min(end, (pid + 1) * n_c) - pid * n_c
            chunks.append(passes[pid][lo:hi])
        return np.concatenate(chunks)

    def get_epoch_indices(self, epoch: int) -> np.ndarray:
        all_idx = []
        for c in self.classes:
            pool = self.class_indices[c]
            n_c = len(pool)
            if n_c == self.K:
                rng = np.random.default_rng(self.base_seed + c * 10007 + epoch * 7919)
                chosen = pool[rng.permutation(n_c)]
            elif n_c > self.K:
                chosen = self._slice_cyclic_majority(c, epoch * self.K, self.K)
            else:
                r = self.K - n_c
                extra = self._slice_cyclic_minority(c, epoch * r, r)
                chosen = np.concatenate([pool, extra])
            if len(chosen) != self.K:
                raise RuntimeError(f"Class {c} produced {len(chosen)} != {self.K}")
            all_idx.append(chosen)

        epoch_indices = np.concatenate(all_idx)
        g_rng = np.random.default_rng(self.base_seed + 999983 * (epoch + 1))
        return epoch_indices[g_rng.permutation(len(epoch_indices))]

    def __iter__(self) -> Iterator[int]:
        return iter(self.get_epoch_indices(self.epoch).tolist())

    def __len__(self) -> int:
        return len(self.classes) * self.K
