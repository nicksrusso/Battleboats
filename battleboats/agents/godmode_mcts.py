"""God-mode MCTS agent — perfect-information UCT over the engine.

Used as a fixed benchmark opponent, not as a trainable agent. "God mode"
means the search operates on the true game state with no fog-of-war
filtering on either side. Leaf evaluation is a short tactical rollout
followed by the value net on the fogged observation of ``side_at_leaf``
(the training distribution). Search expansion still sees the true board.

Vanilla UCT (Kocsis & Szepesvári 2006) with leaf-parallel batches:
    Each batch walks the tree from the root via UCB1 (virtual loss keeps
    in-flight simulations from collapsing onto one path), expands one
    untried action at each reached leaf, runs a short tactical rollout,
    scores remaining leaves in one value-net forward, and backpropagates.
    Final move = child of root with the most visits.

Negamax backup convention:
    Node.total_value is stored from the perspective of node.side_to_move.
    When backpropagating, sign-flip at each step up the tree.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from battleboats.core.actions import Action
    from battleboats.core.gameEngine import gameEngine
    from battleboats.training.value_net import ValueNet

from battleboats.agents.rust_mcts_engine import current_player_of, observation_of, turn_of, winner_of, wrap_engine
from battleboats.agents.tactical_rollout import apply_tactical_rollout

DEFAULT_C = math.sqrt(2)
DEFAULT_ITERATIONS = 10000
DEFAULT_LEAF_BATCH = 32
DEFAULT_VIRTUAL_LOSS = 1.0
# Engine steps of the tactical policy before the value-net leaf.
# 0 = evaluate immediately. The requested default is a short 20–40 step burst.
ROLLOUT_STEP_BUDGET = 32

# Cache loaded nets per process so harvest/benchmark workers load once.
_NET_CACHE: dict[tuple[str, str], "ValueNet"] = {}


@dataclass(frozen=True)
class LeafConfig:
    """How a leaf value is turned into the backed-up search value.

    * ``leaf_scale``: multiply the value-net output (in [-1, 1]) so a predicted
      win is at most ``leaf_scale`` while a real terminal win stays +-1. With
      the default 1.0 a saturated prediction (0.98) is nearly as good as a win.
    * ``logit_temp``: if set, use ``tanh(logit / T)`` of the net's pre-tanh
      logit instead of its output, so saturated 0.98 vs 0.995 still differ.
    * ``turn_discount``: multiply every leaf (terminal included) by
      ``gamma ** (turns elapsed since the root)`` so sooner wins score higher.
    Defaults reproduce the original search.
    """

    leaf_scale: float = 1.0
    logit_temp: Optional[float] = None
    turn_discount: float = 1.0
    # Progressive widening: a node may hold at most max(pw_min, ceil(pw_c * N**pw_alpha))
    # children. None = expand every action before going deeper (original UCT).
    pw_c: Optional[float] = None
    pw_alpha: float = 0.5
    pw_min: int = 2
    # Order newly expanded actions by a one-ply value-net prior instead of list order.
    prior: bool = False
    # Rollout policy before the leaf: "tactical" (original short tactical policy)
    # or "scripted" (fog scripted agent plays both sides for rollout_steps steps).
    rollout_policy: str = "tactical"
    rollout_doctrine: str = "BALANCED_ADAPTIVE"
    # Whose fogged observation the value net scores a leaf from:
    #   "to_move": the side to move at the leaf (original). Under fog the two
    #             views are not zero-sum, so leaves after an EndTurn (opponent to
    #             move) are scored from the opponent's view and negated, which
    #             undervalues ending the turn.
    #   "root":    always the root player's view; negated when the leaf's side to
    #             move is the opponent, so the stored value keeps the leaf-side
    #             convention used by negamax backup.
    leaf_perspective: str = "to_move"
    # Selection rule: "uct" (original UCB1) or "puct" (AlphaZero-style
    # Q + c_puct * P(a) * sqrt(N_parent) / (1 + N(a)), P from the plan-head clone).
    selection: str = "uct"
    c_puct: float = 1.5
    prior_temperature: float = 1.0
    prior_checkpoint: Optional[str] = None
    prior_device: str = "cpu"

    def __post_init__(self) -> None:
        if self.leaf_perspective not in ("to_move", "root"):
            raise ValueError(f"leaf_perspective must be 'to_move' or 'root', got {self.leaf_perspective!r}")
        if self.selection not in ("uct", "puct"):
            raise ValueError(f"selection must be 'uct' or 'puct', got {self.selection!r}")
        if self.selection == "puct" and not self.prior_checkpoint:
            raise ValueError("selection='puct' needs prior_checkpoint (plan-head clone)")

    @property
    def is_default(self) -> bool:
        return (
            self.leaf_scale == 1.0
            and self.logit_temp is None
            and self.turn_discount == 1.0
            and self.pw_c is None
            and not self.prior
            and self.rollout_policy == "tactical"
            and self.leaf_perspective == "to_move"
            and self.selection == "uct"
        )


DEFAULT_LEAF = LeafConfig()


@dataclass
class SearchStats:
    """Leaf accounting for one search (or accumulated over many)."""

    simulations: int = 0
    terminal_leaves: int = 0  # terminal at the leaf itself (in tree)
    terminal_after_rollout: int = 0  # terminal only after the tactical rollout
    net_leaves: int = 0

    def add(self, other: "SearchStats") -> None:
        self.simulations += other.simulations
        self.terminal_leaves += other.terminal_leaves
        self.terminal_after_rollout += other.terminal_after_rollout
        self.net_leaves += other.net_leaves


@dataclass
class Node:
    """One node in the MCTS search tree."""

    parent: Optional["Node"]
    action_in: Optional["Action"]  # action that led to this node from parent
    side_to_move: int  # whose turn it is AT this node
    untried_actions: List["Action"]  # legal actions not yet expanded into children
    children: List["Node"] = field(default_factory=list)
    visits: int = 0
    total_value: float = 0.0  # from the perspective of side_to_move (negamax)
    engine_turn: int = 0  # engine turn at this node (turn discount)
    widened: bool = False  # progressive widening: untried actions already prior-ordered
    action_priors: Optional[dict] = None  # PUCT: action key -> prior probability
    engine_ref: Any = None  # PUCT: engine state AT this node (for deferred prior eval)


def load_mcts_value_net(checkpoint: str | Path, device: str = "auto") -> "ValueNet":
    """Load a value-net checkpoint once per (path, device) in this process.

    ``device`` is ``cpu``, ``cuda``, ``cuda:N``, or ``auto`` (see
    ``battleboats.training.device.resolve_device``). The model is returned
    in eval mode on that device.
    """
    from battleboats.training.device import resolve_device
    from battleboats.training.value_net import load_value_checkpoint

    path = str(Path(checkpoint).expanduser().resolve())
    if not Path(path).is_file():
        raise FileNotFoundError(f"value-net checkpoint not found: {path}")
    dev = resolve_device(device)
    key = (path, str(dev))
    model = _NET_CACHE.get(key)
    if model is None:
        model, _ = load_value_checkpoint(path, map_location=dev)
        model.to(dev)
        model.eval()
        _NET_CACHE[key] = model
    return model


def _run_search(
    engine: "gameEngine",
    player_id: int,
    rng: random.Random,
    iterations: int,
    c: float,
    value_net: "ValueNet",
    leaf_batch: int = DEFAULT_LEAF_BATCH,
    rollout_steps: int = ROLLOUT_STEP_BUDGET,
    virtual_loss: float = DEFAULT_VIRTUAL_LOSS,
    leaf_cfg: LeafConfig = DEFAULT_LEAF,
    stats: Optional[SearchStats] = None,
    root: Optional[Node] = None,
    target_visits: Optional[int] = None,
) -> Node:
    """Run UCT for `iterations` and return the populated root node.

    Tree reuse: pass an existing ``root`` (detached, ``parent is None``) whose
    statistics belong to ``engine``'s position; the new simulations add to it.
    With ``target_visits``, simulate only until ``root.visits >= target_visits``
    (at most ``iterations`` simulations), so visits inherited by a reused
    subtree count toward the budget.

    Shared core of `godmode_mcts_action` and `godmode_mcts_search`. Returning
    the root lets callers extract either the best action, the mean root value
    (negamax-corrected to root's POV), the visit distribution, or all three.

    Simulations are collected in leaf-parallel batches of ``leaf_batch``.
    Virtual loss is applied along each in-flight path so the next selection
    in the same batch diversifies; one GPU forward scores the non-terminal
    leaves, then virtual loss is undone and the real values backpropagate.
    """
    engine = wrap_engine(engine)
    if root is None:
        root = Node(
            parent=None,
            action_in=None,
            side_to_move=player_id,
            untried_actions=list(engine.enumerate_legal(player_id=player_id)),
            engine_turn=turn_of(engine),
        )
    elif root.parent is not None:
        raise ValueError("reused root must be detached (parent is None)")
    root_turn = turn_of(engine)
    track = stats is not None or leaf_cfg.turn_discount != 1.0

    batch_size = max(1, int(leaf_batch))
    remaining = max(0, int(iterations))
    if target_visits is not None:
        remaining = min(remaining, max(0, int(target_visits) - int(root.visits)))
    use_puct = leaf_cfg.selection == "puct"
    pending: list = []  # PUCT nodes whose prior is computed with the next leaf batch
    if use_puct:
        if root.action_priors is None:
            root.engine_ref = engine.clone()
            _fill_priors([root], leaf_cfg)
    while remaining > 0:
        take = min(batch_size, remaining)
        remaining -= take
        jobs: list[tuple[Node, object, list[Node]]] = []
        for _ in range(take):
            sim = engine.clone()
            if use_puct:
                leaf = _select_puct(root, sim, rng, leaf_cfg, pending)
            else:
                leaf = _select(root, sim, c, rng, leaf_cfg, value_net)
                if not sim.is_terminal() and leaf.untried_actions and _may_widen(leaf, leaf_cfg):
                    leaf = _expand(leaf, sim, rng)
            path = _path_to(leaf)
            _apply_virtual_loss(path, virtual_loss)
            jobs.append((leaf, sim, path))
        if use_puct and pending:
            _fill_priors(pending, leaf_cfg)
            pending = []
        values = _evaluate_batch(
            [sim for _, sim, _ in jobs],
            [leaf_.side_to_move for leaf_, _, _ in jobs],
            value_net,
            rollout_steps,
            leaf_cfg=leaf_cfg,
            root_turn=root_turn,
            stats=stats,
            leaf_terminal=[sim.is_terminal() for _, sim, _ in jobs] if track else None,
            root_player=int(player_id),
        )
        for (leaf, _, path), value in zip(jobs, values):
            _undo_virtual_loss(path, virtual_loss)
            _backprop(leaf, value)

    return root


def godmode_mcts_action(
    engine: "gameEngine",
    player_id: int,
    rng: random.Random,
    value_net: "ValueNet",
    *,
    iterations: int = DEFAULT_ITERATIONS,
    c: float = DEFAULT_C,
    leaf_batch: int = DEFAULT_LEAF_BATCH,
    rollout_steps: int = ROLLOUT_STEP_BUDGET,
    virtual_loss: float = DEFAULT_VIRTUAL_LOSS,
    leaf_cfg: LeafConfig = DEFAULT_LEAF,
    stats: Optional[SearchStats] = None,
) -> "Action":
    """Run UCT from `engine`'s current state and return the best action for `player_id`.

    Preconditions:
        engine.current_player == player_id
        engine.is_terminal() is False
        engine.enumerate_legal(player_id) is non-empty

    Notes:
        - Tree is discarded after each call (no subtree reuse in v1).
        - rng is used for optional rollout action selection and tie-breaking.
        - value_net is the only leaf evaluator (load with load_mcts_value_net).
    """
    root = _run_search(
        engine,
        player_id,
        rng,
        iterations,
        c,
        value_net,
        leaf_batch=leaf_batch,
        rollout_steps=rollout_steps,
        virtual_loss=virtual_loss,
        leaf_cfg=leaf_cfg,
        stats=stats,
    )
    return _best_child_by_visits(root, rng).action_in


def godmode_mcts_search(
    engine: "gameEngine",
    player_id: int,
    rng: random.Random,
    value_net: "ValueNet",
    *,
    iterations: int = DEFAULT_ITERATIONS,
    c: float = DEFAULT_C,
    leaf_batch: int = DEFAULT_LEAF_BATCH,
    rollout_steps: int = ROLLOUT_STEP_BUDGET,
    virtual_loss: float = DEFAULT_VIRTUAL_LOSS,
    leaf_cfg: LeafConfig = DEFAULT_LEAF,
    stats: Optional[SearchStats] = None,
) -> tuple["Action", float]:
    """Run UCT and return (best_action, root_value).

    `root_value = root.total_value / root.visits` is the mean backed-up value
    at the root, in [-1, +1] from `player_id`'s POV (negamax convention —
    root.total_value is already stored from root.side_to_move's perspective,
    which equals `player_id`). This is the higher-quality, lower-variance
    label for value-function regression compared to the terminal MC return,
    bounded by current MCTS strength.
    """
    root = _run_search(
        engine,
        player_id,
        rng,
        iterations,
        c,
        value_net,
        leaf_batch=leaf_batch,
        rollout_steps=rollout_steps,
        virtual_loss=virtual_loss,
        leaf_cfg=leaf_cfg,
        stats=stats,
    )
    root_value = root.total_value / root.visits if root.visits > 0 else 0.0
    return _best_child_by_visits(root, rng).action_in, root_value


def godmode_mcts_search_debug(
    engine: "gameEngine",
    player_id: int,
    rng: random.Random,
    value_net: "ValueNet",
    *,
    iterations: int = DEFAULT_ITERATIONS,
    c: float = DEFAULT_C,
    leaf_batch: int = DEFAULT_LEAF_BATCH,
    rollout_steps: int = ROLLOUT_STEP_BUDGET,
    virtual_loss: float = DEFAULT_VIRTUAL_LOSS,
    leaf_cfg: LeafConfig = DEFAULT_LEAF,
    stats: Optional[SearchStats] = None,
) -> tuple["Action", float, List[dict]]:
    """Like `godmode_mcts_search`, but also returns the root child stats.

    The third element is `root_child_stats(root)` — the per-move (N, Q) table
    for offline inspection. Selection is unchanged (most-visited child), so the
    chosen action still equals the argmax-visits row. Only call this on the
    flag-gated debug path; building the table is cheap but logging it is not.
    """
    root = _run_search(
        engine,
        player_id,
        rng,
        iterations,
        c,
        value_net,
        leaf_batch=leaf_batch,
        rollout_steps=rollout_steps,
        virtual_loss=virtual_loss,
        leaf_cfg=leaf_cfg,
        stats=stats,
    )
    root_value = root.total_value / root.visits if root.visits > 0 else 0.0
    return _best_child_by_visits(root, rng).action_in, root_value, root_child_stats(root)


def root_child_stats(root: Node) -> List[dict]:
    """Per-root-child search summary, visit-sorted (the search's own ranking).

    The standard MCTS-debugging artifact: one row per root move with the
    visit count N (the policy — argmax-N is the move actually selected) and
    the mean backed-up value Q from the ROOT's POV (the value — why). Read
    them together: N is the decision, Q is the justification, and a gap
    between argmax-N and argmax-Q is itself diagnostic. The raw `Action`
    object is returned so the caller can label/serialize it however it
    already does (we don't reach into action formatting here).

    `q_root_pov` negates Q for children whose side-to-move differs from the
    root's (negamax), so every Q is comparable on one +favours-root scale.
    """
    out: List[dict] = []
    for child in sorted(root.children, key=lambda c: -c.visits):
        q_child_pov = child.total_value / child.visits if child.visits else 0.0
        sign = 1 if child.side_to_move == root.side_to_move else -1
        out.append({"action": child.action_in, "visits": child.visits, "q_root_pov": sign * q_child_pov})
    return out


def _debug_print_root(root: Node) -> None:
    """Print top-10 root children by visit count, with Q from root's POV.

    Used to diagnose the search at the root. If a class of actions (e.g.,
    all BuildLanding spawn variants) gets fragmented across many children,
    per-child visits stay low even when the class collectively dominates.
    """
    if not root.children:
        return
    stats = root_child_stats(root)
    print(f"    [mcts root] {len(root.children)} children, {sum(c.visits for c in root.children)} total visits")
    for s in stats[:10]:
        print(f"    [mcts root]   visits={s['visits']:4d}  Q={s['q_root_pov']:+.3f}  {s['action']}")



def rebase_discount(node: Node, factor: float) -> None:
    """Rescale stored values of a subtree after the discount reference turn moves.

    Leaf values are stored discounted by ``turn_discount ** (leaf_turn - root_turn)``.
    Moving the root forward by k turns multiplies every stored leaf value by
    ``turn_discount ** -k``, so every ``total_value`` in the subtree is scaled by
    ``factor = turn_discount ** (old_root_turn - new_root_turn)``.
    """
    stack = [node]
    while stack:
        n = stack.pop()
        n.total_value *= factor
        stack.extend(n.children)


def find_subtree(
    root: Node,
    root_engine: "gameEngine",
    target_engine: "gameEngine",
    max_nodes: int = 20000,
) -> Optional[Tuple[Node, int]]:
    """Find the node under ``root`` whose position equals ``target_engine``.

    ``root_engine`` is the position ``root`` was searched at. Walks the tree,
    replaying actions on clones, and compares ``state_hash``. Returns
    ``(node, depth_in_actions)`` or None if the position is not in the tree.
    Only expanded nodes can match, so a miss just means a fresh search.
    """
    target = target_engine.raw.state_hash()
    if root_engine.raw.state_hash() == target:
        return root, 0
    frontier = [(root, root_engine, 0)]
    seen = 0
    while frontier:
        node, eng, depth = frontier.pop()
        for ch in node.children:
            seen += 1
            if seen > max_nodes:
                return None
            sim = eng.clone()
            sim.step(ch.action_in)
            if sim.raw.state_hash() == target:
                return ch, depth + 1
            if ch.children and not sim.is_terminal():
                frontier.append((ch, sim, depth + 1))
    return None

def _path_to(node: Node) -> list[Node]:
    path: list[Node] = []
    cur: Optional[Node] = node
    while cur is not None:
        path.append(cur)
        cur = cur.parent
    path.reverse()
    return path


def _virtual_loss_delta(node: Node, amount: float) -> float:
    """Signed change to ``node.total_value`` that lowers it for its selector.

    A node is selected by its parent, which reads the child's stored value
    directly when both have the same side to move and negated otherwise
    (see ``_ucb1``). Lowering the child's value as the parent sees it means
    subtracting ``amount`` for a same-side child and adding it for a child
    across an EndTurn boundary. The root has no selector; its sign is moot.
    """
    if node.parent is None or node.side_to_move == node.parent.side_to_move:
        return -amount
    return amount


def _apply_virtual_loss(path: list[Node], amount: float) -> None:
    """Discourage re-selecting an in-flight path (leaf-parallel search).

    The old code subtracted ``amount`` on every node. For a child reached by
    EndTurn the parent negates the child's value, so that made the child look
    BETTER while in flight and batched search piled visits onto EndTurn (with
    the default batch of 32 it declined an immediate home capture and ended
    its turn on the first action of every turn).
    """
    for node in path:
        node.visits += 1
        node.total_value += _virtual_loss_delta(node, amount)


def _undo_virtual_loss(path: list[Node], amount: float) -> None:
    for node in path:
        node.visits -= 1
        node.total_value -= _virtual_loss_delta(node, amount)


def _may_widen(node: Node, cfg: LeafConfig) -> bool:
    """Progressive widening test: may ``node`` add another child?"""
    if cfg.pw_c is None or not node.children:
        return True
    allowed = max(int(cfg.pw_min), math.ceil(float(cfg.pw_c) * max(1, node.visits) ** float(cfg.pw_alpha)))
    return len(node.children) < allowed


def _select(
    node: Node,
    engine: "gameEngine",
    c: float,
    rng: Optional[random.Random] = None,
    cfg: LeafConfig = DEFAULT_LEAF,
    value_net: Optional["ValueNet"] = None,
) -> Node:
    """Descend the tree via UCB1, applying actions to `engine` as we go.

    Stops at a node that is either terminal in `engine`, has untried actions
    (and, with progressive widening, is allowed to add a child), or has no
    children. Mutates `engine` along the path. Caller passes a clone.
    """
    while not engine.is_terminal() and node.children and (
        not node.untried_actions or not _may_widen(node, cfg)
    ):
        if cfg.prior and node.untried_actions and not node.widened:
            _order_by_prior(node, engine, value_net, cfg, rng)
        best_child = max(node.children, key=lambda chld: _ucb1(chld, node.visits, c))
        engine.step(best_child.action_in)
        node = best_child
    if cfg.prior and node.untried_actions and not node.widened and not engine.is_terminal():
        _order_by_prior(node, engine, value_net, cfg, rng)
    return node


def _prior_transform(v: float, cfg: LeafConfig) -> float:
    return float(cfg.leaf_scale) * v if cfg.logit_temp is None else float(cfg.leaf_scale) * v


def _order_by_prior(
    node: Node,
    engine: "gameEngine",
    value_net: Optional["ValueNet"],
    cfg: LeafConfig,
    rng: Optional[random.Random],
) -> None:
    """Sort ``node.untried_actions`` so the best one-ply actions are popped first.

    Each untried action is applied to a clone, optionally followed by the
    tactical rollout, and scored by the value net from ``node``'s side to
    move (terminal results score +-1). Progressive widening then expands the
    most promising actions first instead of the engine's list order. One
    batched forward per node, once per search.
    """
    node.widened = True
    actions = list(node.untried_actions)
    if value_net is None or len(actions) <= 1:
        if rng is not None:
            rng.shuffle(actions)
        node.untried_actions = actions
        return
    side = node.side_to_move
    from battleboats.training.value_net import value_of_observations

    scores = [0.0] * len(actions)
    pend, toks, globs, signs = [], [], [], []
    for i, a in enumerate(actions):
        sim = engine.clone()
        sim.step(a)
        if sim.is_terminal():
            w = winner_of(sim)
            scores[i] = 0.0 if w is None else (1.0 if w == side else -1.0)
            if cfg.turn_discount != 1.0:
                scores[i] *= float(cfg.turn_discount) ** max(0, turn_of(sim) - node.engine_turn)
            scores[i] = scores[i] / max(1e-6, float(cfg.leaf_scale)) if cfg.leaf_scale else scores[i]
            continue
        view = side
        if cfg.leaf_perspective == "root":
            r = node
            while r.parent is not None:
                r = r.parent
            view = r.side_to_move
        t, g = observation_of(sim, view)
        pend.append(i)
        toks.append(t)
        globs.append(g)
        signs.append(1.0 if view == side else -1.0)
    if pend:
        vals = value_of_observations(value_net, toks, globs)
        for i, v, sg in zip(pend, vals, signs):
            scores[i] = sg * float(v)
    jitter = [rng.random() if rng is not None else 0.0 for _ in actions]
    order = sorted(range(len(actions)), key=lambda i: (scores[i], jitter[i]))
    node.untried_actions = [actions[i] for i in order]  # pop() takes the last = best


def _akey(a) -> tuple:
    return tuple(a) if isinstance(a, (list, tuple)) else (a,)


def _fill_priors(nodes: list, cfg: LeafConfig) -> None:
    """Compute clone priors for ``nodes`` (deduplicated) in one batched call."""
    from battleboats.agents.clone_prior import clone_priors, load_prior_net

    todo = []
    seen = set()
    for n in nodes:
        if n.action_priors is None and id(n) not in seen and n.engine_ref is not None:
            seen.add(id(n))
            todo.append(n)
    if not todo:
        return
    net = load_prior_net(cfg.prior_checkpoint, cfg.prior_device)
    states = []
    for n in todo:
        eng = n.engine_ref
        legal = list(n.untried_actions) + [ch.action_in for ch in n.children]
        states.append((eng, int(n.side_to_move), legal))
    res = clone_priors(net, states, temperature=float(cfg.prior_temperature), max_batch=128)
    for n, pr in zip(todo, res):
        n.action_priors = pr
        n.engine_ref = None


def _expand_action(node: Node, engine: "gameEngine", act) -> Node:
    """Expand a SPECIFIC untried action of ``node`` (PUCT picks which one)."""
    node.untried_actions.remove(act)
    engine.step(action=act)
    untried = engine.enumerate_legal(current_player_of(engine)) if not engine.is_terminal() else []
    child = Node(parent=node, action_in=act, side_to_move=current_player_of(engine),
                 untried_actions=untried, engine_turn=turn_of(engine))
    node.children.append(child)
    return child


def _puct_score(q: float, prior: float, parent_visits: int, n: int, c_puct: float) -> float:
    return q + float(c_puct) * float(prior) * math.sqrt(max(1, parent_visits)) / (1.0 + n)


def _select_puct(root: Node, engine: "gameEngine", rng: random.Random, cfg: LeafConfig, pending: list) -> Node:
    """Descend with PUCT; expand the selected untried action (lazy expansion).

    At a node, candidates are its expanded children plus (if widening allows)
    its untried actions, which count as N=0, Q=0 (first-play urgency 0). The
    chosen untried action is expanded and becomes the leaf. A node whose prior
    is still pending (queued in this batch) is treated as a leaf, so its prior
    is evaluated together with the leaf batch before the next batch uses it.
    Returns the leaf node.
    """
    node = root
    while True:
        if engine.is_terminal():
            return node
        if node.action_priors is None:
            return node
        cands = []
        for ch in node.children:
            q = ch.total_value / ch.visits if ch.visits else 0.0
            if ch.side_to_move != node.side_to_move:
                q = -q
            pr = node.action_priors.get(_akey(ch.action_in), 0.0)
            cands.append((_puct_score(q, pr, node.visits, ch.visits, cfg.c_puct), rng.random(), ch, None))
        if node.untried_actions and _may_widen(node, cfg):
            for a in node.untried_actions:
                pr = node.action_priors.get(_akey(a), 0.0)
                cands.append((_puct_score(0.0, pr, node.visits, 0, cfg.c_puct), rng.random(), None, a))
        if not cands:
            return node
        best = max(cands, key=lambda t: (t[0], t[1]))
        if best[2] is not None:
            engine.step(best[2].action_in)
            node = best[2]
            continue
        child = _expand_action(node, engine, best[3])
        if not engine.is_terminal() and child.untried_actions:
            child.engine_ref = engine.clone()
            pending.append(child)
        return child


def _expand(node: Node, engine: "gameEngine", rng: random.Random) -> Node:
    """Pop one untried action from `node`, apply to `engine`, attach a new child.

    Returns the new child node. If `node` has no untried actions (i.e.,
    it's terminal), returns `node` unchanged.
    """
    if len(node.untried_actions) == 0:
        return node

    act = node.untried_actions.pop()
    engine.step(action=act)
    untried_actions = engine.enumerate_legal(current_player_of(engine)) if not engine.is_terminal() else []
    new_child = Node(
        parent=node,
        action_in=act,
        side_to_move=current_player_of(engine),
        untried_actions=untried_actions,
        engine_turn=turn_of(engine),
    )
    node.children.append(new_child)
    return new_child


def _evaluate(
    engine: "gameEngine",
    side_at_leaf: int,
    rng: random.Random,
    value_net: "ValueNet",
    rollout_steps: int = ROLLOUT_STEP_BUDGET,
) -> float:
    """Tactical rollout (optional), then the value-net leaf.

    Plays the short tactical policy for up to ``rollout_steps`` engine
    steps or until terminal. Terminal positions short-circuit to ±1 / 0
    from ``side_at_leaf``'s point of view and never call the net.
    Otherwise the leaf is the value net on the fogged observation of
    ``side_at_leaf`` at the rollout end.

    Mutates `engine`; caller must already hold the clone they care about.
    """
    del rng  # kept for call-site compatibility; the tactical policy is deterministic
    return _evaluate_batch([engine], [side_at_leaf], value_net, rollout_steps)[0]


_ROLLOUT_RNG = random.Random(12345)


def scripted_rollout(engine, steps: int, doctrine: str = "BALANCED_ADAPTIVE") -> int:
    """Play both sides with the fog scripted agent for up to ``steps`` engine steps.

    Unlike the short tactical policy (which never buys and rarely finishes a
    game), the scripted agent builds, sails and captures, so rollouts often
    reach a real terminal result. Each side acts on its own fog view.
    """
    import battleboats_core

    raw = engine.raw if hasattr(engine, "raw") else None
    agents = {0: battleboats_core.ScriptedAgent(doctrine), 1: battleboats_core.ScriptedAgent(doctrine)}
    taken = 0
    budget = max(0, int(steps))
    while taken < budget and not engine.is_terminal():
        pid = current_player_of(engine)
        if raw is not None:
            action = agents[pid].act(raw, pid, _ROLLOUT_RNG)
            engine.step(action)
        else:
            from battleboats.agents.scripted_agent import ScriptedAgent

            action = ScriptedAgent().act(engine, pid, _ROLLOUT_RNG)
            engine.step(action)
        taken += 1
    return taken


def _evaluate_batch(
    engines: list,
    sides: list[int],
    value_net: "ValueNet",
    rollout_steps: int,
    leaf_cfg: LeafConfig = DEFAULT_LEAF,
    root_turn: Optional[int] = None,
    stats: Optional[SearchStats] = None,
    leaf_terminal: Optional[list] = None,
    root_player: Optional[int] = None,
) -> list[float]:
    """Score a batch of leaves with at most one value-net forward.

    Terminal positions (at the leaf or after the rollout) score +-1 / 0.
    Other leaves score the value net, transformed by ``leaf_cfg``.
    """
    from battleboats.training.value_net import logits_of_observations, value_of_observations

    use_logit = leaf_cfg.logit_temp is not None

    if len(engines) != len(sides):
        raise ValueError("engines and sides must have the same length")
    values = [0.0] * len(engines)
    pending_idx: list[int] = []
    tokens_list = []
    globals_list = []
    budget = max(0, int(rollout_steps))
    discounts = [1.0] * len(engines)
    root_view = leaf_cfg.leaf_perspective == "root" and root_player is not None
    view_sign = [1.0] * len(engines)
    for i, (engine, side) in enumerate(zip(engines, sides)):
        if stats is not None:
            stats.simulations += 1
        was_terminal = bool(leaf_terminal[i]) if leaf_terminal is not None else engine.is_terminal()
        if budget and not engine.is_terminal():
            if leaf_cfg.rollout_policy == "scripted":
                scripted_rollout(engine, budget, leaf_cfg.rollout_doctrine)
            else:
                apply_tactical_rollout(engine, budget)
        if leaf_cfg.turn_discount != 1.0 and root_turn is not None:
            discounts[i] = float(leaf_cfg.turn_discount) ** max(0, turn_of(engine) - int(root_turn))
        if engine.is_terminal():
            if stats is not None:
                if was_terminal:
                    stats.terminal_leaves += 1
                else:
                    stats.terminal_after_rollout += 1
            winner = winner_of(engine)
            if winner is None:
                values[i] = 0.0
            else:
                values[i] = 1.0 if winner == side else -1.0
            values[i] *= discounts[i]
            continue
        if stats is not None:
            stats.net_leaves += 1
        if root_view and int(side) != int(root_player):
            tokens, globs = observation_of(engine, int(root_player))
            view_sign[i] = -1.0  # value is from the root player's view; store from the leaf side
        else:
            tokens, globs = observation_of(engine, side)
        pending_idx.append(i)
        tokens_list.append(tokens)
        globals_list.append(globs)
    if pending_idx:
        if use_logit:
            import math

            temp = float(leaf_cfg.logit_temp)
            scored = [math.tanh(z / temp) for z in logits_of_observations(value_net, tokens_list, globals_list)]
        else:
            scored = value_of_observations(value_net, tokens_list, globals_list)
        for i, value in zip(pending_idx, scored):
            values[i] = view_sign[i] * float(leaf_cfg.leaf_scale) * float(value) * discounts[i]
    return values


def _backprop(leaf: Node, value_at_leaf: float) -> None:
    """Propagate `value_at_leaf` from the leaf up to the root.

    `value_at_leaf` is in [-1, +1] from `leaf.side_to_move`'s perspective
    (as returned by _evaluate). Walk up the tree from `leaf`; at each
    node, increment visits and add the value translated to that node's
    side-to-move (same sign if sides match, negated if they differ).

    Sides only flip across EndTurn boundaries, so the per-node `==` check
    correctly handles multi-action turns.
    """
    node: Optional[Node] = leaf
    while node is not None:
        node.visits += 1
        sign = 1.0 if node.side_to_move == leaf.side_to_move else -1.0
        node.total_value += sign * value_at_leaf
        node = node.parent


def _ucb1(child: Node, parent_visits: int, c: float) -> float:
    """UCB1 score for `child` evaluated from its parent.

    Returns +inf for unvisited children to force initial exploration.
    """
    if child.visits == 0:
        return float("inf")

    raw_exploit = child.total_value / child.visits
    exploit = raw_exploit if child.side_to_move == child.parent.side_to_move else -1 * raw_exploit
    explore = c * math.sqrt(math.log(parent_visits) / child.visits)
    return exploit + explore


def _best_child_by_visits(node: Node, rng: random.Random) -> Node:
    """Return the most-visited child of `node`; break visit ties on mean Q.

    Visit count is more stable than mean value for final move selection —
    the most-visited child is the one UCT kept committing to. But when the
    action space is large enough that vanilla UCT can't break ties via
    exploration (i.e. branching factor ≥ iteration budget so every child
    gets the same number of visits), falling back to mean Q lets the
    value net's leaf signal decide instead of a coin flip.
    """
    max_visits = max(child.visits for child in node.children)
    top = [child for child in node.children if child.visits == max_visits]
    if len(top) == 1:
        return top[0]

    def q_from_root_pov(child: Node) -> float:
        q = child.total_value / child.visits
        return q if child.side_to_move == node.side_to_move else -q

    max_q = max(q_from_root_pov(child) for child in top)
    best = [child for child in top if q_from_root_pov(child) >= max_q - 1e-12]
    return rng.choice(best)
