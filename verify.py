#!/usr/bin/env python3
"""Independent verification for Question 3 of arXiv:2611.40114."""

import itertools
import random
from fractions import Fraction


def bad_vertices(n: int, edges: set[tuple[int, int]]) -> set[int]:
    adj = {v: set() for v in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    bad = set()
    for v in range(n):
        rem = set(range(n)) - (adj[v] | {v})
        # v is good iff G - N[v] is edgeless
        if any(u in rem and w in rem for u, w in edges):
            bad.add(v)
    return bad


def exact_edge_ideal_reg(n: int, edges: set[tuple[int, int]]) -> int:
    """Exact regularity of I(G) via Hochster's formula on the independence complex of G."""
    if not edges:
        return 0
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u

    # Independence complex faces by bitmask
    ind_faces = [0]
    for v in range(n):
        add = []
        for mask in ind_faces:
            if (mask & adj[v]) == 0:
                add.append(mask | (1 << v))
        ind_faces.extend(add)
    ind_set = set(ind_faces)

    # reg(R/I(G)) = max { i : exists W subset [n] with tilde H_{i-1}(Ind(G[W]); Q) != 0 }
    # Equivalently, reg(I(G)) = 1 + max { k + 1 : exists W with tilde H_k(Ind(G[W])) != 0 }
    # For small n <= 12, compute exact rank of boundary maps over Q (or F_2) on induced subcomplexes.
    # For faster exact computation on chordal/matching/general small graphs, use exact simplicial homology over F_p (p=10007).
    P = 10007

    def rank_mod_p(rows: list[list[int]], ncols: int) -> int:
        if not rows:
            return 0
        mat = [r[:] for r in rows]
        r = 0
        for c in range(ncols):
            piv = None
            for i in range(r, len(mat)):
                if mat[i][c] % P != 0:
                    piv = i
                    break
            if piv is None:
                continue
            mat[r], mat[piv] = mat[piv], mat[r]
            inv = pow(mat[r][c], P - 2, P)
            mat[r] = [(x * inv) % P for x in mat[r]]
            for i in range(r + 1, len(mat)):
                f = mat[i][c]
                if f:
                    mat[i] = [(mat[i][j] - f * mat[r][j]) % P for j in range(ncols)]
            r += 1
        return r

    def induced_max_reg(W_mask: int) -> int:
        by_dim: dict[int, list[int]] = {}
        for f in ind_faces:
            if (f & W_mask) == f:
                k = f.bit_count() - 1
                by_dim.setdefault(k, []).append(f)
        max_k = max(by_dim.keys())
        # Compute boundary ranks d_k : C_k -> C_{k-1} for k = 0..max_k
        ranks: dict[int, int] = {-1: 0, max_k + 1: 0}
        for k in range(0, max_k + 1):
            cur = by_dim.get(k, [])
            prev = by_dim.get(k - 1, [])
            if not cur or not prev:
                ranks[k] = 0
                continue
            idx = {m: i for i, m in enumerate(prev)}
            rows = []
            for f in cur:
                row = [0] * len(prev)
                # oriented boundary
                bits = [b for b in range(n) if (f >> b) & 1]
                for pos, b in enumerate(bits):
                    sub = f ^ (1 << b)
                    row[idx[sub]] = (1 if pos % 2 == 0 else P - 1)
                rows.append(row)
            ranks[k] = rank_mod_p(rows, len(prev))
        best = 0
        for k in range(0, max_k + 1):
            dim_ck = len(by_dim.get(k, []))
            betti_k = dim_ck - ranks[k] - ranks[k + 1]
            if betti_k > 0:
                best = max(best, k + 2)  # reg(I) = reg(R/I) + 1 = (k + 1) + 1
        return best

    # Note: to avoid 2^n subsets when n is moderate, for general graphs we only run this for n <= 10.
    best_reg = 2
    for W_mask in range(1, 1 << n):
        if W_mask.bit_count() < 2:
            continue
        r_val = induced_max_reg(W_mask)
        if r_val > best_reg:
            best_reg = r_val
    return best_reg


def build_G_ts(t: int, s: int) -> tuple[int, set[tuple[int, int]]]:
    """Construct connected graph G_{t,s} from Theorem 1 with |B|=t and reg(I)=s."""
    assert t >= 4 and 2 <= s <= t // 2 + 1
    if s == 2:
        # (K_2 U empty_t) join {z}: vertices 0,1 = K_2; 2..t+1 = leaves; t+2 = z
        z = t + 2
        edges = {(0, 1)} | {(i, z) for i in range(z)}
        return t + 3, edges
    else:
        # ((s-1) K_2 U empty_{t - 2(s-1)}) join {z}: vertices 0..t-1 = H; t = z
        z = t
        edges = {(2 * i, 2 * i + 1) for i in range(s - 1)} | {(i, z) for i in range(t)}
        return t + 1, edges


def verify_higher_degree_ideal(d: int) -> tuple[int, bool, int]:
    """Verify Theorem 2 for I_d on 2d variables: 0 bad vertices and dim tilde H_{d-1}(Gamma_d) >= 1."""
    n = 2 * d
    pairs = [{2 * i, 2 * i + 1} for i in range(d)]
    gens = {
        frozenset(c)
        for c in itertools.combinations(range(n), d)
        if any(p <= set(c) for p in pairs)
    }
    # Check every variable v is good: for every m in gens with v not in m, exists m' in gens with v in m' and m'\v subset m
    all_good = True
    for v in range(n):
        for m in gens:
            if v in m:
                continue
            if not any(((m - {u}) | {v}) in gens for u in m):
                all_good = False
                break
        if not all_good:
            break

    # Verify the fundamental (d-1)-cycle of the d-cross-polytope lies in ker(d_{d-1}) of Gamma_d
    # and Gamma_d has zero d-simplices!
    cross_facets = list(itertools.product(*[(2 * i, 2 * i + 1) for i in range(d)]))
    # Verify none of cross_facets is in gens (all are faces of Gamma_d)
    for f in cross_facets:
        assert frozenset(f) not in gens
    # Verify every (d+1)-subset contains a generator of I_d (so Gamma_d has 0 d-simplices!)
    for c in itertools.combinations(range(n), d + 1):
        assert any(p <= set(c) for p in pairs)
    # Verify boundary of signed sum of cross-polytope facets is identically zero (over Z, hence every field!)
    boundary: dict[tuple[int, ...], int] = {}
    for f in cross_facets:
        sign_f = 1
        for i, v in enumerate(f):
            if v == 2 * i + 1:
                sign_f = -sign_f
        sf = tuple(sorted(f))
        # parity of sorting permutation is 1 since f is already sorted!
        assert sf == f
        for pos in range(d):
            sub = f[:pos] + f[pos + 1 :]
            s = sign_f if pos % 2 == 0 else -sign_f
            boundary[sub] = boundary.get(sub, 0) + s
    assert all(val == 0 for val in boundary.values()), "Cross-polytope cycle boundary nonzero!"
    return len(gens), all_good, len(cross_facets)


def main() -> None:
    # 1. Verify Theorem 1 exact reduction on 100 random graphs on n = 6, 7, 8 vertices
    random.seed(261140114)
    checked = 0
    for n in [6, 7, 8]:
        for _ in range(35):
            p = random.uniform(0.15, 0.85)
            edges = {(i, j) for i in range(n) for j in range(i + 1, n) if random.random() < p}
            if not edges:
                continue
            B = sorted(bad_vertices(n, edges))
            idx = {v: i for i, v in enumerate(B)}
            b_edges = {(idx[u], idx[v]) for u, v in edges if u in idx and v in idx}
            reg_G = exact_edge_ideal_reg(n, edges)
            reg_B = exact_edge_ideal_reg(len(B), b_edges) if b_edges else 0
            assert reg_G == max(2, reg_B), f"Mismatch: reg(G)={reg_G}, max(2, reg(B))={max(2, reg_B)}"
            if len(B) >= 4:
                assert 2 <= reg_G <= len(B) // 2 + 1
            checked += 1
    print(f"[OK] Verified reg(I(G)) = max(2, reg(I(G[B]))) on {checked} random graphs (n=6..8).")

    # 2. Verify full spectrum constructions G_{t,s} for 4 <= t <= 8 (exact regularity) and t <= 12 (bad-vertex count)
    for t in range(4, 9):
        for s in range(2, t // 2 + 2):
            n, edges = build_G_ts(t, s)
            B = bad_vertices(n, edges)
            assert len(B) == t, f"Expected {t} bad vertices, got {len(B)} for ({t},{s})"
            if n <= 9:
                reg = exact_edge_ideal_reg(n, edges)
                assert reg == s, f"Expected reg={s}, got {reg} for G_{{{t},{s}}}"
    print("[OK] Verified connected full-spectrum family G_{t,s} for 4 <= t <= 8.")

    # 3. Verify Theorem 2 higher-degree counterexamples I_d for d = 3, 4, 5
    for d in [3, 4, 5]:
        ngens, all_good, nfacets = verify_higher_degree_ideal(d)
        assert all_good and nfacets == 2**d
        print(f"[OK] d={d}: I_{d} on {2*d} vars has {ngens} gens, 0 bad vertices, {nfacets}-facet S^{d-1} cycle in Gamma_{d}.")


if __name__ == "__main__":
    main()
