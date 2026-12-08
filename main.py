"""Exact 0/1 knapsack solver.

Reads the only file in /input (``<id>.in``) and writes one answer per case
to /output/<id>.out.  If there is no /input file (local use), it reads
stdin and writes stdout instead.

Per case it first tries a Pareto-frontier sweep, which is very fast when
few (weight, value) pairs are nondominated, with a work budget; if the
frontier grows too large it falls back to the cheapest exact method for
the case's shape: DP over capacities, DP over values, or meet in the
middle.  Cases where every usable item fits are answered by summation.
"""

import os
import sys
from bisect import bisect_right
from heapq import nlargest


def solve_capacity(items, cap):
    """DP over capacities: dp[w] = best value within capacity w."""
    dp = [0] * (cap + 1)
    for wt, val in items:
        for w in range(cap, wt - 1, -1):
            nv = dp[w - wt] + val
            if nv > dp[w]:
                dp[w] = nv
    return dp[cap]


def solve_value(items, cap, total_value):
    """DP over values: dp[v] = least weight achieving value v."""
    dp = [cap + 1] * (total_value + 1)
    dp[0] = 0
    for wt, val in items:
        for v in range(total_value, val - 1, -1):
            nv = dp[v - val] + wt
            if nv < dp[v]:
                dp[v] = nv
    for v in range(total_value, -1, -1):
        if dp[v] <= cap:
            return v
    return 0


def _enumerate(items, cap):
    pairs = [(0, 0)]
    for wt, val in items:
        pairs += [(w + wt, v + val) for w, v in pairs if w + wt <= cap]
    return pairs


def solve_mitm(items, cap):
    """Meet in the middle with a Pareto-pruned second half."""
    half = len(items) // 2
    left = _enumerate(items[:half], cap)
    right = _enumerate(items[half:], cap)
    right.sort(key=lambda p: (p[0], -p[1]))
    weights = []
    values = []
    best = -1
    for w, v in right:
        if v > best:
            weights.append(w)
            values.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(weights, cap - w) - 1
        if i >= 0:
            total = v + values[i]
            if total > ans:
                ans = total
    return ans


def solve_frontier(items, cap, budget):
    """Pareto frontier sweep; return None if the work budget runs out."""
    frontier = [(0, 0)]
    work = 0
    for wt, val in items:
        work += len(frontier)
        if work > budget:
            return None
        cand = [(w + wt, v + val) for w, v in frontier if w + wt <= cap]
        merged = []
        i = j = 0
        best = -1
        lf = len(frontier)
        lc = len(cand)
        while i < lf or j < lc:
            if j >= lc or (i < lf and frontier[i][0] <= cand[j][0]):
                w, v = frontier[i]
                i += 1
            else:
                w, v = cand[j]
                j += 1
            if v > best:
                merged.append((w, v))
                best = v
        frontier = merged
    return frontier[-1][1]


def _group_by_weight(items, cap):
    """Keep, per weight, only the most valuable items a solution can use."""
    by_weight = {}
    for wt, val in items:
        by_weight.setdefault(wt, []).append(val)
    grouped = []
    for wt, vals in by_weight.items():
        keep = cap // wt
        if len(vals) > keep:
            vals = nlargest(keep, vals)
        grouped.extend((wt, v) for v in vals)
    return grouped


def solve_case(items, cap, total_weight, total_value):
    if not items or cap <= 0:
        return 0
    if total_weight <= cap:
        return total_value
    if len(items) > 1000:
        items = _group_by_weight(items, cap)
        total_weight = sum(w for w, _ in items)
        total_value = sum(v for _, v in items)
        if total_weight <= cap:
            return total_value
    n = len(items)
    eff_cap = cap if cap < total_weight else total_weight

    cap_cost = n * eff_cap if eff_cap <= 3_000_000 else None
    val_cost = n * total_value if total_value <= 3_000_000 else None
    mitm_cost = (1 << ((n + 1) // 2)) * 8 if n <= 34 else None
    costs = [
        (c, name)
        for c, name in ((cap_cost, "cap"), (val_cost, "val"), (mitm_cost, "mitm"))
        if c is not None
    ]
    if not costs:
        # Outside the guaranteed bounds: frontier without a budget.
        return solve_frontier(items, cap, 1 << 62)
    alt_cost, method = min(costs)
    if method != "val":
        ans = solve_frontier(items, cap, max(10_000, alt_cost // 4))
        if ans is not None:
            return ans
    if method == "cap":
        return solve_capacity(items, eff_cap)
    if method == "val":
        return solve_value(items, cap, total_value)
    return solve_mitm(items, cap)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        if idx + 1 >= len(nums):
            out.append("0")
            continue
        n = nums[idx]
        cap = nums[idx + 1]
        idx += 2
        items = []
        total_weight = 0
        total_value = 0
        base = 0  # value of zero-weight items, always taken
        end = idx + 2 * n
        if end > len(nums):
            end = len(nums) - (len(nums) - idx) % 2
        for i in range(idx, end, 2):
            wt = nums[i]
            val = nums[i + 1]
            if val <= 0:
                continue
            if wt <= 0:
                base += val
            elif wt <= cap:
                items.append((wt, val))
                total_weight += wt
                total_value += val
        idx += 2 * n
        out.append(str(base + solve_case(items, cap, total_weight, total_value)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    name = None
    try:
        for entry in os.listdir("/input"):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
