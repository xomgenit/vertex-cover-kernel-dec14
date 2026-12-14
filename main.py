import os
import sys

sys.setrecursionlimit(10000)


def branch_cover(adj, full):
    """Exact minimum vertex cover by branch-and-reduce with memoisation.

    Reductions: isolated vertices are dropped; for a leaf, some optimum
    contains its neighbour, so take the neighbour and delete it.
    Branching on a maximum-degree vertex v: either v is in the cover
    (cost 1, delete v) or it is not (every neighbour must be, cost deg,
    delete v and its neighbours).
    """
    memo = {0: 0}

    def rec(mask):
        add = 0
        while True:
            if not mask:
                return add
            hit = memo.get(mask)
            if hit is not None:
                return add + hit
            leaf = -1
            maxv = -1
            maxd = -1
            iso = 0
            m = mask
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (adj[v] & mask).bit_count()
                if d == 0:
                    iso |= lsb
                elif d == 1:
                    leaf = v
                if d > maxd:
                    maxd = d
                    maxv = v
            if iso:
                mask &= ~iso
                continue
            if leaf >= 0:
                u = (adj[leaf] & mask).bit_length() - 1
                add += 1
                mask &= ~(1 << u)
                continue
            break
        v = maxv
        bit = 1 << v
        nb = adj[v] & mask
        a = 1 + rec(mask & ~bit)
        b = maxd + rec(mask & ~bit & ~nb)
        r = a if a < b else b
        memo[mask] = r
        return add + r

    return rec(full)


def clique_alpha(n, adj):
    """Size of a maximum independent set = maximum clique of complement.

    Bitset branch-and-bound (Tomita/BBMC style): greedy colouring of the
    candidate set in the complement graph gives the upper bound, vertices
    are tried in reverse colour order, and a greedy clique seeds the
    lower bound.  Vertices are relabelled by complement degree first.
    """
    full = (1 << n) - 1
    cadj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
    order = sorted(range(n), key=lambda v: -cadj[v].bit_count())
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    ca = [0] * n
    for i, v in enumerate(order):
        m = cadj[v]
        nm = 0
        while m:
            lsb = m & -m
            nm |= 1 << pos[lsb.bit_length() - 1]
            m ^= lsb
        ca[i] = nm

    best = 0
    starts = n if n < 6 else 6
    for s in range(starts):
        cand = ca[s] | (1 << s)
        size = 0
        while cand:
            bv = -1
            bd = -1
            m = cand
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (ca[v] & cand).bit_count()
                if d > bd:
                    bd = d
                    bv = v
            size += 1
            cand &= ca[bv]
        if size > best:
            best = size
    best_box = [best]

    def expand(depth, cand):
        verts = []
        colors = []
        p = cand
        k = 0
        while p:
            k += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                p ^= lsb
                verts.append(v)
                colors.append(k)
                avail &= ~ca[v]
                avail ^= lsb
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best_box[0]:
                return
            v = verts[i]
            cand &= ~(1 << v)
            new_cand = cand & ca[v]
            if new_cand:
                expand(depth + 1, new_cand)
            elif depth + 1 > best_box[0]:
                best_box[0] = depth + 1

    expand(0, full)
    return best_box[0]


def bipartite_cover(n, adj):
    """Minimum vertex cover of a bipartite graph, or None if not bipartite.

    Koenig's theorem: the size equals a maximum matching, found here by
    simple augmenting paths (n <= 40, so Kuhn's algorithm is plenty).
    """
    color = [-1] * n
    color[0] = 0
    stack = [0]
    while stack:
        v = stack.pop()
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            if color[u] < 0:
                color[u] = color[v] ^ 1
                stack.append(u)
            elif color[u] == color[v]:
                return None
    match_r = [-1] * n

    def augment(v, seen):
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            if seen[u]:
                continue
            seen[u] = True
            if match_r[u] < 0 or augment(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    matching = 0
    for v in range(n):
        if color[v] == 0 and augment(v, [False] * n):
            matching += 1
    return matching


def solve_component(n, adj):
    if n <= 1:
        return 0
    edges = 0
    for v in range(n):
        edges += adj[v].bit_count()
    edges //= 2
    if edges == n * (n - 1) // 2:
        return n - 1
    bip = bipartite_cover(n, adj)
    if bip is not None:
        return bip
    if edges * 2 <= 5 * n:
        return branch_cover(adj, (1 << n) - 1)
    return n - clique_alpha(n, adj)


def solve_graph(n, adj):
    mask = 0
    for v in range(n):
        if adj[v]:
            mask |= 1 << v
    total = 0
    while mask:
        lsb = mask & -mask
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            m = frontier
            while m:
                b = m & -m
                nxt |= adj[b.bit_length() - 1]
                m ^= b
            frontier = nxt & mask & ~comp
            comp |= frontier
        mask &= ~comp
        verts = []
        m = comp
        while m:
            b = m & -m
            verts.append(b.bit_length() - 1)
            m ^= b
        k = len(verts)
        if k == n:
            total += solve_component(n, adj)
        else:
            pos = {v: i for i, v in enumerate(verts)}
            sub = [0] * k
            for i, v in enumerate(verts):
                mm = adj[v] & comp
                nm = 0
                while mm:
                    b = mm & -mm
                    nm |= 1 << pos[b.bit_length() - 1]
                    mm ^= b
                sub[i] = nm
            total += solve_component(k, sub)
    return total


def main():
    in_name = None
    try:
        names = os.listdir("/input")
        if names:
            in_name = names[0]
    except OSError:
        in_name = None
    if in_name is not None:
        with open("/input/" + in_name, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    out = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    text = "\n".join(out) + "\n"
    if in_name is not None:
        out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
        with open("/output/" + out_name, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
