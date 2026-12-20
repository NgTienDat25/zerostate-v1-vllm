"""
Coalition Lemma 1 (< 2 Depth-Independent Bound) & Online RadixPromote-Tree
($O(B log B)$ Dinkelbach Bottom-Up Tree-DP Primal-Dual Materialization Scheduler).

Implements:
1. Exact Cascade HBM Step Cost: Cost_t(M_t) = |M_t^{active}| + rho * |E_t^{active}|
2. Coalition Binary Tree Counterexample (Depth 4, 16 leaves + 1 root side-leaf, L_edge=63, rho=1/64):
   Every single internal node has marginal gain -1/64 = -0.015625 < 0, trapping single-node local search
   forever at 31.53125 S/step vs OPT 17.000 S/step (1.855x full / 1.796x subtree).
3. Exact Offline Optimal Static/Phase Anchor Solver via Tree-DP (for Lemma 1 & LB verification).
4. Online RadixPromote-Tree: O(|V_active| log(1/eps)) Dinkelbach Bottom-Up Tree-DP finding the
   maximum-ROI coalition S*_t = argmax_{S != empty} (Cost(M_t) - Cost(M_t U S)) / |S|,
   accumulating online dual credits and promoting when coalition credit reaches C_mat * |S*_t|.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class RadixTreeNode:
    node_id: int
    parent_id: Optional[int]
    edge_len: int                 # number of tokens on edge (parent -> node)
    children: List[int] = field(default_factory=list)
    is_promoted: bool = False     # True if materialized as full S_anchor (root is always True)
    credit: float = 0.0           # Online dual credit accumulated by RadixPromote-Tree / ++
    is_monoid: bool = False       # True if incoming edge (parent -> node) has been collapsed to O(1) Monoid (Phi, Psi)
    monoid_credit: float = 0.0    # Online dual credit for Tri-Modal Monoid collapse (Theorem 3A)


class DynamicRadixTree:
    """Dynamic Radix Tree supporting token append, branching, leaf pruning, and exact Cascade cost."""

    def __init__(self, rho: float = 1.0 / 64.0):
        self.rho = float(rho)
        self.nodes: Dict[int, RadixTreeNode] = {
            0: RadixTreeNode(node_id=0, parent_id=None, edge_len=0, is_promoted=True)
        }
        self.active_leaves: Set[int] = set()
        self._next_id = 1

    def add_child(self, parent_id: int, edge_len: int = 0, active_leaf: bool = True) -> int:
        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = RadixTreeNode(node_id=nid, parent_id=parent_id, edge_len=edge_len)
        self.nodes[parent_id].children.append(nid)
        if active_leaf:
            self.active_leaves.add(nid)
            self.active_leaves.discard(parent_id)
        return nid

    def grow_active_leaves(self, tokens: int = 1) -> None:
        for lid in list(self.active_leaves):
            self.nodes[lid].edge_len += tokens

    def prune_leaf(self, leaf_id: int) -> None:
        self.active_leaves.discard(leaf_id)

    def active_subgraph_and_reach(self, anchors: Optional[Set[int]] = None) -> Tuple[List[int], Set[int], Set[int]]:
        """
        Trace upward from every active leaf to its nearest promoted anchor in `anchors` (default: current promoted set).
        Returns:
          - topo_active_nodes: list of all nodes visited (topological root-down order)
          - active_anchors: subset of anchors actually read by >=1 active leaf
          - active_edges: set of nodes u whose incoming edge (parent(u) -> u) is traversed before hitting an anchor
        """
        if anchors is None:
            anchors = {u for u, nd in self.nodes.items() if nd.is_promoted}
        anchors = anchors | {0}

        active_anchors: Set[int] = set()
        active_edges: Set[int] = set()
        visited_all: Set[int] = set()

        for leaf in self.active_leaves:
            cur = leaf
            while cur is not None:
                visited_all.add(cur)
                if cur in anchors:
                    active_anchors.add(cur)
                    break
                active_edges.add(cur)
                cur = self.nodes[cur].parent_id

        # Also collect full ancestor tree of active_leaves for Tree-DP candidate optimization
        all_anc: Set[int] = set()
        for leaf in self.active_leaves:
            cur = leaf
            while cur is not None and cur not in all_anc:
                all_anc.add(cur)
                cur = self.nodes[cur].parent_id

        # Root-down BFS order over all_anc
        order: List[int] = []
        queue = [0] if 0 in all_anc else []
        idx = 0
        while idx < len(queue):
            u = queue[idx]
            idx += 1
            order.append(u)
            for c in self.nodes[u].children:
                if c in all_anc:
                    queue.append(c)

        return order, active_anchors, active_edges

    def step_cost(self, anchors: Optional[Set[int]] = None) -> float:
        """Exact Cascade HBM step cost (in units of S_t matrix size): |M_active| + rho * sum_{e in E_active} len(e)."""
        if not self.active_leaves:
            return 0.0
        _, act_anc, act_edges = self.active_subgraph_and_reach(anchors)
        edge_tokens = sum(self.nodes[u].edge_len for u in act_edges)
        return float(len(act_anc)) + self.rho * float(edge_tokens)

    def single_node_marginal_gains(self) -> Dict[int, float]:
        """Compute Cost(M) - Cost(M U {u}) for every unpromoted active ancestor u."""
        base = self.step_cost()
        order, _, _ = self.active_subgraph_and_reach()
        cur_anchors = {u for u, nd in self.nodes.items() if nd.is_promoted}
        gains: Dict[int, float] = {}
        for u in order:
            if u not in cur_anchors:
                gains[u] = base - self.step_cost(cur_anchors | {u})
        return gains

    def exact_tree_dp_min_cost(
        self,
        lambda_per_new_anchor: float = 0.0,
        base_anchors: Optional[Set[int]] = None,
    ) -> Tuple[float, Set[int]]:
        """
        Exact O(|V_active|) Bottom-Up Tree-DP solving:
          min_{S subseteq V \\ M} [ Cost_t(M U S) + lambda * |S| ]
        Key tree-Markov observation:
          For any subtree rooted at u, its cost ONLY depends on ONE boolean:
          `reaches_above` = whether >= 1 active leaf inside subtree(u) is NOT blocked by any anchor in subtree(u)!
          - If u is an anchor (either u in M, or chosen in S):
              u blocks all leaves in subtree(u) -> `reaches_above = False` above u!
              Subtree cost at u:
                * If u is an active leaf OR >=1 child has `reaches_above=True`: u is an ACTIVE anchor (pays +1.0 S,
                  plus lambda if u not in M). Wait: if NO leaf reaches u (all children blocked below u and u not leaf),
                  u is NOT read (`active_anchor` only counts anchors reached by >=1 leaf!).
                  Even simpler: never need to promote an unreachable node (cost 0 without promoting).
          - If u is NOT an anchor:
              * If u is an active leaf or >=1 child has `reaches_above=True`, then `reaches_above=True` above u,
                so incoming edge `parent(u) -> u` IS traversed and pays `rho * edge_len(u)`!
              * If no leaf reaches u (`reaches_above=False`), incoming edge pays 0.

        Returns (min_ penalized_cost, optimal_new_coalition S).
        """
        if not self.active_leaves:
            return 0.0, set()

        if base_anchors is None:
            base_anchors = {u for u, nd in self.nodes.items() if nd.is_promoted}
        base_anchors = base_anchors | {0}

        order, _, _ = self.active_subgraph_and_reach(base_anchors)
        active_set = set(order)

        INF = 1e18
        # dp[u][0]: min cost of subtree(u) (including incoming edge of u!) when NO leaf escapes above u (reaches_above=False)
        # dp[u][1]: min cost of subtree(u) (including incoming edge of u!) when >=1 leaf escapes above u (reaches_above=True)
        dp0: Dict[int, float] = {}
        dp1: Dict[int, float] = {}
        # Backpointers: choice[u][r] = (promote_u: bool, child_states: Dict[c, int])
        choice0: Dict[int, Tuple[bool, Dict[int, int]]] = {}
        choice1: Dict[int, Tuple[bool, Dict[int, int]]] = {}

        for u in reversed(order):
            nd = self.nodes[u]
            ch = [c for c in nd.children if c in active_set]
            is_leaf = (u in self.active_leaves)

            # Combine children into two aggregate sums:
            #   all_zero_cost: every child has r_c = 0 (no child escapes to u)
            #   any_one_cost:  >= 1 child has r_c = 1 (at least one child escapes to u)
            all_zero_cost = 0.0
            all_zero_map: Dict[int, int] = {}
            min_Child_Best = 0.0
            best_map: Dict[int, int] = {}
            any_one_picked = False
            best_flip_delta = INF
            best_flip_child = -1

            for c in ch:
                c0, c1 = dp0[c], dp1[c]
                all_zero_cost += c0
                all_zero_map[c] = 0
                if c1 <= c0:
                    min_Child_Best += c1
                    best_map[c] = 1
                    any_one_picked = True
                else:
                    min_Child_Best += c0
                    best_map[c] = 0
                    if (c1 - c0) < best_flip_delta:
                        best_flip_delta = c1 - c0
                        best_flip_child = c

            if is_leaf:
                # Leaf itself generates escape demand at u regardless of children
                escape_at_u_min_cost = min_Child_Best
                escape_at_u_map = best_map
                no_escape_possible = False
            else:
                no_escape_possible = True
                if len(ch) == 0:
                    escape_at_u_min_cost = INF
                    escape_at_u_map = {}
                elif any_one_picked:
                    escape_at_u_min_cost = min_Child_Best
                    escape_at_u_map = dict(best_map)
                elif best_flip_child != -1 and best_flip_delta < INF / 2:
                    escape_at_u_min_cost = min_Child_Best + best_flip_delta
                    escape_at_u_map = dict(best_map)
                    escape_at_u_map[best_flip_child] = 1
                else:
                    escape_at_u_min_cost = INF
                    escape_at_u_map = {}

            in_base = (u in base_anchors)
            edge_cost = 0.0 if u == 0 else self.rho * float(nd.edge_len)

            # Option A: u is an ANCHOR (allowed always: free if in_base, else +lambda_per_new_anchor)
            # If any demand reaches u, u becomes an ACTIVE anchor (+1.0 S) and blocks escape above u (r_u = 0).
            # (If no demand reaches u and in_base, u is inactive anchor -> cost = all_zero_cost, r_u = 0.)
            best_d0 = INF
            best_c0: Tuple[bool, Dict[int, int]] = (False, {})

            # Subcase A1: u is anchor AND >=1 leaf reaches u -> pays 1.0 + (0 if in_base else lambda)
            if escape_at_u_min_cost < INF / 2:
                pen = 0.0 if in_base else lambda_per_new_anchor
                cand = escape_at_u_min_cost + 1.0 + pen
                if cand < best_d0:
                    best_d0 = cand
                    best_c0 = (not in_base, escape_at_u_map)

            # Subcase A2 / B0: NO leaf reaches u at all (only if not is_leaf) -> r_u = 0 without needing u!
            if no_escape_possible and all_zero_cost < best_d0:
                best_d0 = all_zero_cost
                best_c0 = (False, all_zero_map)

            dp0[u] = best_d0
            choice0[u] = best_c0

            # Option B: u is NOT an anchor (forbidden if u in base_anchors!) AND >=1 leaf escapes above u (r_u = 1)
            if in_base or escape_at_u_min_cost >= INF / 2:
                dp1[u] = INF
                choice1[u] = (False, {})
            else:
                dp1[u] = escape_at_u_min_cost + edge_cost
                choice1[u] = (False, escape_at_u_map)

        # At root 0 (always in base_anchors -> dp1[0] = INF), total optimal objective is dp0[0]!
        opt_val = dp0[0]
        chosen_new: Set[int] = set()
        stack: List[Tuple[int, int]] = [(0, 0)]
        while stack:
            u, r = stack.pop()
            prom, cmap = choice0[u] if r == 0 else choice1[u]
            if prom:
                chosen_new.add(u)
            for c, rc in cmap.items():
                stack.append((c, rc))
        return opt_val, chosen_new

    def find_max_roi_coalition(self, tol: float = 1e-7, max_iter: int = 32) -> Tuple[float, Set[int]]:
        """
        $O(B log B)$ Dinkelbach fractional solver using `exact_tree_dp_min_cost`:
          lambda* = max_{S != empty} [ Cost(M) - Cost(M U S) ] / |S|
        Notice: max_S [Cost(M) - Cost(M U S) - lambda |S|] > 0  <=>  min_S [Cost(M U S) + lambda |S|] < Cost(M)!
        Returns (lambda_star, coalition S_star). If no improving coalition exists, returns (0.0, empty set).
        """
        base_cost = self.step_cost()
        # Check at lambda = 0 whether ANY coalition strictly reduces step_cost
        min0, S0 = self.exact_tree_dp_min_cost(lambda_per_new_anchor=1e-9)
        if not S0 or (base_cost - (min0 - 1e-9 * len(S0))) <= 1e-9:
            return 0.0, set()

        # Dinkelbach Newton-bisection (converges quadratically in ~5-8 iterations!)
        best_S = S0
        best_roi = (base_cost - self.step_cost({u for u, nd in self.nodes.items() if nd.is_promoted} | S0)) / len(S0)

        for _ in range(max_iter):
            val, S_cand = self.exact_tree_dp_min_cost(lambda_per_new_anchor=best_roi)
            # g(lambda) = Cost(M) - min_S [Cost(M U S) + lambda |S|] >= 0
            gap = base_cost - val
            if not S_cand or gap <= tol:
                break
            cur_anchors = {u for u, nd in self.nodes.items() if nd.is_promoted}
            new_roi = (base_cost - self.step_cost(cur_anchors | S_cand)) / len(S_cand)
            if new_roi <= best_roi + tol:
                best_S = S_cand
                best_roi = new_roi
                break
            best_S = S_cand
            best_roi = new_roi

        return best_roi, best_S

    def radix_promote_tree_step(self, c_mat: float = 1.0) -> Tuple[float, Set[int]]:
        """
        Execute one online step of `RadixPromote-Tree`:
          1. Find max-ROI coalition (lambda*, S*) via Dinkelbach Tree-DP BEFORE paying step decode cost
             (or accumulate credit and promote fused when sum_{u in S*} credit[u] >= c_mat * |S*|).
          2. Credit each u in S* by += lambda*; if coalition credit reaches c_mat * |S*|, promote S*
             (paying c_mat * |S*| materialization HBM)!
          3. Pay Cascade decode step_cost(M_t).
        Returns (total_hbm_this_step_in_S_units, promoted_this_step).
        """
        promoted_now: Set[int] = set()
        mat_cost = 0.0

        # Allow cascading coalition promotions if multiple levels mature on the same step
        while True:
            roi, S_star = self.find_max_roi_coalition()
            if roi <= 1e-9 or not S_star:
                break
            for u in S_star:
                self.nodes[u].credit += roi
            tot_credit = sum(self.nodes[u].credit for u in S_star)
            if tot_credit + 1e-9 >= c_mat * len(S_star):
                for u in S_star:
                    self.nodes[u].is_promoted = True
                    self.nodes[u].credit = 0.0
                promoted_now |= S_star
                mat_cost += c_mat * len(S_star)
            else:
                break

        decode_cost = self.step_cost()
        return mat_cost + decode_cost, promoted_now

    def _active_ancestor_order(self) -> Tuple[List[int], Set[int]]:
        """Root-down BFS order of all nodes reaching at least one active leaf."""
        all_anc: Set[int] = set()
        for leaf in self.active_leaves:
            cur: Optional[int] = leaf
            while cur is not None and cur not in all_anc:
                all_anc.add(cur)
                cur = self.nodes[cur].parent_id
        order: List[int] = []
        q = [0] if 0 in all_anc else []
        idx = 0
        while idx < len(q):
            u = q[idx]
            idx += 1
            order.append(u)
            for c in self.nodes[u].children:
                if c in all_anc:
                    q.append(c)
        return order, all_anc

    def effective_edge_weight(
        self,
        u: int,
        monoid_cost_fn: Optional[Callable[[int], float]] = None,
        use_monoid_state: bool = False,
    ) -> float:
        if u == 0:
            return 0.0
        nd = self.nodes[u]
        raw_w = self.rho * float(nd.edge_len)
        if monoid_cost_fn is None:
            return raw_w
        m_e = float(monoid_cost_fn(nd.edge_len))
        if use_monoid_state:
            return min(raw_w, m_e) if nd.is_monoid else raw_w
        return min(raw_w, m_e)

    def optional_anchor_cost(
        self,
        anchors: Optional[Set[int]] = None,
        monoid_cost_fn: Optional[Callable[[int], float]] = None,
        use_monoid_state: bool = False,
    ) -> float:
        """
        Exact monotone optional-anchor step cost f_t^opt(M) = min_{A subseteq M, 0 in A} C_t^forced(A),
        computed in ONE O(|V_active|) bottom-up pass via the Exact Step-Cost Identity:
          f_t^opt(M) = G_M(0) + sum_{u != 0} min(G_M(u), w_t(u)).
        """
        if not self.active_leaves:
            return 0.0
        cur_M = ({u for u, nd in self.nodes.items() if nd.is_promoted} if anchors is None else set(anchors)) | {0}
        order, all_anc = self._active_ancestor_order()
        INF = 1e18
        G: Dict[int, float] = {}
        cap: Dict[int, float] = {}
        absorbed_sum = 0.0
        for u in reversed(order):
            ch = [c for c in self.nodes[u].children if c in all_anc]
            F_tilde = INF if (u in self.active_leaves) else sum(cap[c] for c in ch)
            G[u] = min(1.0, F_tilde) if (u in cur_M) else F_tilde
            if u != 0:
                w = self.effective_edge_weight(u, monoid_cost_fn=monoid_cost_fn, use_monoid_state=use_monoid_state)
                ab = min(G[u], w)
                absorbed_sum += ab
                cap[u] = INF if G[u] >= INF / 2 else max(0.0, G[u] - w)
        return G[0] + absorbed_sum

    def radix_promote_tree_pp_step(
        self,
        c_mat: float = 1.0,
        unary_push: bool = True,
        monoid_cost_fn: Optional[Callable[[int], float]] = None,
        c_mon: float = 0.0,
    ) -> Tuple[float, Set[int]]:
        """
        RadixPromote-Tree++ (Exact O(|V_t|) Primal-Dual Water-Filling Online Scheduler):
          - Uses monotone optional-anchor execution f_t^opt(M_t) (eliminates 1/rho forced-barrier exploit).
          - Runs ONE O(|V_t|) bottom-up G_M(u) + top-down equal water-filling pass per sub-step (no Dinkelbach loop!).
          - Provably strictly < 4.0-competitive in Model II for ALL depths D, fanouts B, coalitions, and C_mat > 0
            (and <= 2.0-competitive on static trees & unary chains).
          - When `monoid_cost_fn` is provided (Tri-Modal Radix DAG mode, Theorem 3A):
              * If c_mon == 0: clamps edge weight directly to min(rho * L_e, m_e).
              * If c_mon > 0: accumulates online monoid dual credit eta_e = (min(G_M(u), rho*L_e) - m_e)_+
                and collapses edge e to O(1) Monoid once monoid_credit[e] >= c_mon (provably < 5.0-competitive!).
        Returns (total_hbm_this_step_in_S_units, promoted_nodes_this_step).
        """
        if not self.active_leaves:
            return 0.0, set()

        INF = 1e18
        M = {u for u, nd in self.nodes.items() if nd.is_promoted} | {0}
        order, all_anc = self._active_ancestor_order()
        online_monoid = (monoid_cost_fn is not None and c_mon > 0.0)

        def solve_dual_and_cost(cur_M: Set[int]) -> Tuple[float, Dict[int, float], Dict[int, float]]:
            G: Dict[int, float] = {}
            cap: Dict[int, float] = {}
            absorbed: Dict[int, float] = {}
            eta: Dict[int, float] = {}
            for u in reversed(order):
                ch = [c for c in self.nodes[u].children if c in all_anc]
                F_tilde = INF if (u in self.active_leaves) else sum(cap[c] for c in ch)
                G[u] = min(1.0, F_tilde) if (u in cur_M) else F_tilde
                if u != 0:
                    w = self.effective_edge_weight(u, monoid_cost_fn=monoid_cost_fn, use_monoid_state=online_monoid)
                    absorbed[u] = min(G[u], w)
                    cap[u] = INF if G[u] >= INF / 2 else max(0.0, G[u] - w)
                    if online_monoid and not self.nodes[u].is_monoid:
                        m_e = float(monoid_cost_fn(self.nodes[u].edge_len))
                        eta[u] = max(0.0, absorbed[u] - m_e)
                    else:
                        eta[u] = 0.0
            opt_cost = G[0] + sum(absorbed[u] for u in order if u != 0)

            F: Dict[int, float] = {0: G[0]}
            beta: Dict[int, float] = {0: 0.0}
            gamma: Dict[int, float] = {}
            for u in order:
                if u != 0:
                    F[u] = beta[u] + absorbed[u]
                gamma[u] = 0.0 if (u in cur_M) else max(0.0, F[u] - 1.0)
                if u in self.active_leaves:
                    continue
                ch = [c for c in self.nodes[u].children if c in all_anc]
                if not ch:
                    continue
                finite = sorted([c for c in ch if cap[c] < INF / 2], key=lambda c: cap[c])
                infs = [c for c in ch if cap[c] >= INF / 2]
                rem = F[u]
                k_rem = len(ch)
                for i, c in enumerate(finite):
                    if rem <= cap[c] * k_rem:
                        share = rem / k_rem
                        for c2 in finite[i:] + infs:
                            beta[c2] = share
                        rem = 0.0
                        break
                    beta[c] = cap[c]
                    rem -= cap[c]
                    k_rem -= 1
                else:
                    if infs:
                        share = rem / len(infs)
                        for c2 in infs:
                            beta[c2] = share
            return opt_cost, gamma, eta

        tau = 0.0
        mat_cost = 0.0
        promoted_now: Set[int] = set()

        while tau < 1.0 - 1e-12:
            _, gamma, eta = solve_dual_and_cost(M)
            dt = 1.0 - tau
            for u in order:
                if u not in M and gamma[u] > 1e-12:
                    dt = min(dt, max(0.0, (c_mat - self.nodes[u].credit) / gamma[u]))
                if online_monoid and u != 0 and not self.nodes[u].is_monoid and eta[u] > 1e-12:
                    dt = min(dt, max(0.0, (c_mon - self.nodes[u].monoid_credit) / eta[u]))

            for u in order:
                if u not in M and gamma[u] > 1e-12:
                    self.nodes[u].credit += dt * gamma[u]
                if online_monoid and u != 0 and not self.nodes[u].is_monoid and eta[u] > 1e-12:
                    self.nodes[u].monoid_credit += dt * eta[u]
            tau += dt

            triggered = [u for u in order if u not in M and gamma[u] > 1e-12 and self.nodes[u].credit >= c_mat - 1e-9]
            mon_triggered = [
                u for u in order
                if online_monoid and u != 0 and not self.nodes[u].is_monoid
                and eta[u] > 1e-12 and self.nodes[u].monoid_credit >= c_mon - 1e-9
            ]
            if not triggered and not mon_triggered:
                break

            to_promote: Set[int] = set()
            for v in triggered:
                cur = v
                if unary_push:
                    while cur not in self.active_leaves:
                        act_ch = [c for c in self.nodes[cur].children if c in all_anc]
                        if len(act_ch) == 1:
                            cur = act_ch[0]
                        else:
                            break
                to_promote.add(cur)

            for u in to_promote:
                if u not in M:
                    self.nodes[u].is_promoted = True
                    M.add(u)
                    promoted_now.add(u)
                    mat_cost += c_mat

            for u in mon_triggered:
                if not self.nodes[u].is_monoid:
                    self.nodes[u].is_monoid = True
                    mat_cost += c_mon

        decode_cost, _, _ = solve_dual_and_cost(M)
        return mat_cost + decode_cost, promoted_now


def build_coalition_binary_tree(
    depth: int = 4,
    l_edge: int = 63,
    rho: float = 1.0 / 64.0,
    include_root_side_leaf: bool = True,
) -> DynamicRadixTree:
    """
    Construct the Lemma 1 Coalition Binary Tree counterexample:
      - Complete binary tree of depth `depth` (2^depth leaves) hanging off a depth-1 trunk child of root 0,
        every internal & leaf edge of length `l_edge = 63` (with `rho = 1/64`, so `rho * l_edge = 63/64 < 1.0`!).
      - Plus 1 short side-leaf directly under root 0 (`edge_len = 0` or `1`) keeping root 0 ALWAYS active!
    Result:
      - Promoting ANY single internal node u adds +1.0 S anchor (since root 0 stays active via side-leaf
        or sibling subtree!) while saving ONLY 63/64 = 0.984375 S -> marginal gain = -1/64 = -0.015625 S < 0!
      - Promoting the FULL internal coalition eliminates ALL interior edges + only pays leaf anchors!
    """
    tree = DynamicRadixTree(rho=rho)
    if include_root_side_leaf:
        tree.add_child(0, edge_len=1, active_leaf=True)

    # Trunk child under root 0 (edge_len = l_edge), followed by depth-4 binary tree (2^depth = 16 leaves, 31 edges of l_edge total!)
    trunk = tree.add_child(0, edge_len=l_edge, active_leaf=False)
    frontier = [trunk]
    for lvl in range(1, depth + 1):
        is_leaf_lvl = (lvl == depth)
        next_frontier = []
        for p in frontier:
            for _ in range(2):
                c = tree.add_child(p, edge_len=l_edge, active_leaf=is_leaf_lvl)
                next_frontier.append(c)
        frontier = next_frontier
    return tree
