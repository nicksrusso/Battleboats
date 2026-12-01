"""Policy network — encoder + autoregressive (asset, verb, target) heads + value.

The action-producing successor to `TransformerValueModel` (value-only). Same
entity-token encoder (`policy_architecture.md` §2), but instead of pooling
straight to a scalar we keep the PER-ENTITY embeddings and feed three
autoregressive heads (§3 Head A, §4 Head V, §5 Head T) plus a non-autoregressive
value head (§6).

Why this shape (the RL intuition, not just the wiring):
  - PPO needs, for every action it took, the policy's log-prob of that action and
    a state value V(s). The heads produce the log-prob; the value head the baseline.
  - The action is a FACTORED triple (asset, verb, target) with prefix-dependent
    legality. We decompose the joint as
        log pi(a,v,t | s) = log pi(a|s) + log pi(v|s,a) + log pi(t|s,a,v)
    (§7). Each head sees the SAMPLED upstream choices (prefix-feeding), not the
    logits — that is what makes the factorization correct.
  - Pointer head for asset/attack because their candidate count is variable
    (ships come and go); categorical for verb/move/ship-type because those domains
    are fixed and small. See §9.

TWO CALL PATHS — keep them straight, they share the heads but differ in control flow:
  - `act(...)`   — rollout/inference. STRICTLY SEQUENTIAL: sample asset, feed its
                   embedding to the verb head, sample verb, route to a target
                   sub-head, sample target. Three dependent forward passes. Returns
                   the sampled triple + joint log-prob + value, for the rollout buffer.
  - `evaluate_actions(...)` — PPO update. The triple was ALREADY sampled and stored;
                   re-run all heads in PARALLEL on the stored prefix to get the
                   CURRENT policy's log-prob + entropy + value of those same actions.
                   No sampling here. This is the ratio numerator in PPO's clip.

MASKING DISCIPLINE (the silent-bug minefield):
  - Mask BEFORE softmax by setting illegal logits to -inf (§ "mask before softmax").
    Illegal actions then get exactly zero probability AND zero gradient.
  - Masks come from the ENGINE/ENV (legal-action queries), passed in here — this
    module does NOT know the rules. Contract for each mask is in the docstrings.
  - Fog of war is enforced UPSTREAM: enemies with no sighting are not even tokens,
    so the attack pointer physically cannot point at them (§5a).
  - At least one legal option must exist per active head, or softmax over all -inf
    gives NaNs. `endturn` is the always-legal escape hatch (see VERB convention).

STATUS: implemented. Smoke-tested — act() (both target and no-target verbs) and
evaluate_actions() (mixed-verb batch + backward) run end-to-end against a fake
masks object. STILL TODO before training: (1) the real `masks` object, built by
the env from engine legal-action queries (contract below), and (2) a numerical
unit test of the joint log-prob against a hand-computed example (§7 warns the
factor sum is easy to mis-add — the smoke test only checks shape/finiteness/grad).
"""

from __future__ import annotations

from typing import Optional

import torch

from battleboats.envs.observation import GLOBALS_DIM
from torch import nn
from torch.distributions import Categorical

# --- Action factor vocabularies (mirror core/actions.py + ship_type.py) -------
# Verb order is load-bearing: it IS the verb_idx used everywhere. Keep in sync
# with the 8 Action dataclasses in core/actions.py.
VERB_NAMES = [
    "move",  # MoveAction          -> target: direction (categorical)
    "attack",  # AttackAction        -> target: enemy entity (pointer)
    "build_ship",  # BuildShipAction     -> target: ship type (categorical)
    "build_port",  # BuildPortAction     -> target: direction (categorical)
    "capture",  # CapturePortAction   -> target: implicit (adjacent port)
    "load",  # MerchantLoadAction  -> target: implicit
    "unload",  # MerchantUnloadAction-> target: implicit
    "endturn",  # EndTurnAction       -> target: none; always-legal escape hatch
]
VERB_TO_IDX = {name: i for i, name in enumerate(VERB_NAMES)}
assert VERB_TO_IDX["move"] == 0
NUM_VERBS = len(VERB_NAMES)

# Verbs whose target needs a sub-head. The rest (capture/load/unload/endturn) have
# an implicit-or-no target, so Head T is SKIPPED and contributes log pi(t|...) = 0.
VERBS_WITH_TARGET = ("attack", "move", "build_ship", "build_port")

NUM_DIRECTIONS = 4  # N/E/S/W — Manhattan movement is 4-directional (move + build_port)
NUM_SHIP_TYPES = 8  # ShipType enum cardinality (build_ship target)

# Factorization order of the action triple (PolicyNetwork(action_order=...)).
#   asset_first: log pi(a|s) + log pi(v|s,a) + log pi(t|s,a,v)   (original)
#   verb_first:  log pi(v|s) + log pi(a|s,v) + log pi(t|s,v,a)
ACTION_ORDERS = ("asset_first", "verb_first")
MOVE_VERB = 0  # VERB_NAMES.index("move"), asserted below


# =============================================================================
# Reusable head primitives
# =============================================================================
class PointerHead(nn.Module):
    """Variable-cardinality selector: score each candidate embedding by dot
    product with a learned query, mask, softmax. Used by Head A (assets) and the
    attack target sub-head (enemies). Output width = number of candidates = adapts
    to the board, no fixed cap (§3).

    cond_dim is the width of the conditioning vector (Head A: d_model; attack
    sub-head: context + e_asset + e_verb, so 3*d_model).
    """

    def __init__(self, cond_dim: int, d_model: int):
        super().__init__()
        # Project the conditioning vector down to a query in the embedding space,
        # so score_i = q . e_i is a dot product in R^d_model.
        self.query_mlp = nn.Sequential(nn.Linear(cond_dim, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

    def forward(self, cond: torch.Tensor, candidate_emb: torch.Tensor, candidate_mask: torch.Tensor) -> torch.Tensor:
        """cond: (B, cond_dim)   candidate_emb: (B, N, d_model)   candidate_mask: (B, N) bool.
        Returns masked logits (B, N) — one score per candidate entity.

        - Use `self.query_mlp(cond)` to produce a query q of shape (B, d_model), so
          that the head can phrase a different "what entity do I want?" question per
          board while its weights stay fixed.
        - Use `torch.einsum('bd,bnd->bn', q, candidate_emb)` (or bmm with
          q.unsqueeze(1)) to dot the query against every entity, so that output
          element i becomes the compatibility score q · eᵢ. This is the step whose
          WIDTH equals N — it adapts to the board with no fixed output layer.
        - Use `scores.masked_fill(~candidate_mask, float('-inf'))` so that illegal
          entities get exactly zero probability AND zero gradient once softmaxed
          (masking BEFORE the softmax is what makes both true).

        Return the raw masked logits, NOT a softmax — hand them to
        `masked_categorical` so ONE distribution is reused for sample / log_prob /
        entropy (single source of truth → no train-vs-rollout drift).
        """
        q = self.query_mlp(cond)  # (B, d_model) — the "what am I looking for?" query
        scores = torch.einsum("bd,bnd->bn", q, candidate_emb)  # (B, N) dot per entity
        return scores.masked_fill(~candidate_mask, float("-inf"))


class CategoricalHead(nn.Module):
    """Fixed-width selector over a small static domain (verbs, directions, ship
    types). MLP from the conditioning vector to `num_options` logits, masked (§4).
    """

    def __init__(self, cond_dim: int, num_options: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.ReLU(), nn.Linear(hidden, num_options))

    def forward(self, cond: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """cond: (B, cond_dim)   legal_mask: (B, num_options) bool.
        Returns masked logits (B, num_options).

        - Use `self.mlp(cond)` to map the conditioning vector straight to one logit
          per fixed option (verb / direction / ship type), so that — unlike the
          pointer head — the output width is FIXED and learned. That's correct here
          because this domain (e.g. the 8 verbs) never changes size board to board.
        - Use `logits.masked_fill(~legal_mask, float('-inf'))` so that illegal
          options drop out, same discipline as the pointer head.

        Return raw masked logits; let `masked_categorical` build the distribution.
        """
        logits = self.mlp(cond)  # (B, num_options)
        return logits.masked_fill(~legal_mask, float("-inf"))


def _deep_mlp(in_dim: int, hidden: int, out_dim: int, layers: int) -> nn.Sequential:
    mods = []
    d = in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class DeepPointerHead(PointerHead):
    """PointerHead with a deeper query MLP (verb-first move-asset head)."""

    def __init__(self, cond_dim: int, d_model: int, hidden: int, layers: int = 2):
        nn.Module.__init__(self)
        self.query_mlp = _deep_mlp(cond_dim, hidden, d_model, layers)


class DeepCategoricalHead(CategoricalHead):
    """CategoricalHead with a deeper MLP (verb-first move-target head)."""

    def __init__(self, cond_dim: int, num_options: int, hidden: int, layers: int = 2):
        nn.Module.__init__(self)
        self.mlp = _deep_mlp(cond_dim, hidden, num_options, layers)


class TargetHead(nn.Module):
    """Head T — routes to a target sub-head by the sampled verb (§5).

    Sub-heads:
      attack     -> PointerHead over enemy entity embeddings (variable count)
      move       -> CategoricalHead over NUM_DIRECTIONS
      build_ship -> CategoricalHead over NUM_SHIP_TYPES
      build_port -> CategoricalHead over NUM_DIRECTIONS
      capture/load/unload/endturn -> no sub-head; target is implicit/none.

    cond for every sub-head is [context, e_asset, e_verb] (3*d_model): the global
    summary plus the embeddings of the chosen asset and a learned verb embedding.
    """

    def __init__(self, d_model: int):
        super().__init__()
        cond_dim = 3 * d_model
        self.attack = PointerHead(cond_dim=cond_dim, d_model=d_model)
        self.move = CategoricalHead(cond_dim=cond_dim, num_options=NUM_DIRECTIONS)
        self.build_ship = CategoricalHead(cond_dim=cond_dim, num_options=NUM_SHIP_TYPES)
        self.build_port = CategoricalHead(cond_dim=cond_dim, num_options=NUM_DIRECTIONS)

    def forward(self, verb_name: str, cond: torch.Tensor, target_mask: torch.Tensor, candidate_emb=None):
        """Route to ONE sub-head by verb_name and return its masked logits.

        Called the same way from both paths — the only difference is who supplies
        the rows: act() passes the whole (B=1) batch; evaluate_actions() passes one
        verb's GROUP of rows at a time (see its loop). So this stays a clean scalar
        dispatch; the batching lives in the caller.

        - `attack` -> the pointer sub-head scores `candidate_emb` (the entity
          embeddings) against the query; target_mask (B, N) keeps only legal enemies.
        - move / build_port / build_ship -> the matching categorical sub-head over a
          fixed option set; candidate_emb is ignored.
        Returns logits (B, N) for attack or (B, K) for the categorical verbs.
        """
        if verb_name == "attack":
            return self.attack(cond, candidate_emb, target_mask)
        if verb_name == "move":
            return self.move(cond, target_mask)
        if verb_name == "build_ship":
            return self.build_ship(cond, target_mask)
        if verb_name == "build_port":
            return self.build_port(cond, target_mask)
        raise ValueError(f"{verb_name} has no target sub-head (not in VERBS_WITH_TARGET)")


# =============================================================================
# Full policy network
# =============================================================================
class PolicyNetwork(nn.Module):
    """tokens (B, N, token_dim) + pad_mask (B, N) -> sampled (asset, verb, target),
    joint log-prob, and V(s).

    Shares the encoder design of TransformerValueModel but exposes the per-entity
    embeddings (needed by the pointer heads), not just the pooled context.
    """

    def __init__(
        self,
        token_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        skill_count: int = 0,
        globals_dim: int = GLOBALS_DIM,
        plan_types: int = 0,
        action_order: str = "asset_first",
        move_hidden: int = 0,
        move_layers: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.globals_dim = int(globals_dim)
        # Optional buy-plan head (see battleboats/training/plan_clone.py): an
        # unmasked categorical over hull types read off the pooled context. The
        # current plan itself enters as extra one-hot globals (globals_dim then
        # includes them). 0 keeps the old network.
        self.plan_types = int(plan_types)
        if self.plan_types > 0:
            self.plan_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, self.plan_types))
        # One-hot skill / unit type, consumed as an embedding added to the
        # pooled context. 0 keeps the old network (no skill input).
        self.skill_count = int(skill_count)
        if self.skill_count > 0:
            self.skill_embed = nn.Embedding(self.skill_count, d_model)

        # --- Encoder (identical recipe to TransformerValueModel) ---
        self.proj = nn.Linear(token_dim, d_model)
        # Board-wide features (cash, counts, turn, board size) become one extra
        # token so every entity can attend to them. Entity indices stay aligned
        # with ActionMasks: encode() prepends this token, then slices it off
        # before the pointer heads.
        self.global_proj = nn.Linear(self.globals_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        # --- Heads ---
        if action_order not in ACTION_ORDERS:
            raise ValueError(f"action_order must be one of {ACTION_ORDERS}, got {action_order!r}")
        self.action_order = action_order
        self.move_hidden = int(move_hidden)
        self.move_layers = int(move_layers)
        if action_order == "asset_first":
            # Head A conditions on the pooled context only (d_model).
            self.head_asset = PointerHead(cond_dim=d_model, d_model=d_model)
            # Head V conditions on [context, e_asset] (2*d_model).
            self.head_verb = CategoricalHead(cond_dim=2 * d_model, num_options=NUM_VERBS)
        else:
            # Verb first: Head V on the context; then a verb-conditioned pointer
            # over assets ([context, e_verb] -> query); move gets its own deeper
            # asset query and a deeper direction head (move_hidden wide,
            # move_layers hidden layers; 0 = 2*d_model).
            mh = self.move_hidden or 2 * d_model
            self.vf_verb = CategoricalHead(cond_dim=d_model, num_options=NUM_VERBS)
            self.vf_asset = PointerHead(cond_dim=2 * d_model, d_model=d_model)
            self.vf_move_asset = DeepPointerHead(2 * d_model, d_model, hidden=mh, layers=self.move_layers)
            self.vf_move_target = DeepCategoricalHead(3 * d_model, NUM_DIRECTIONS, hidden=mh, layers=self.move_layers)
        # Learned verb embedding, so Head T can be fed e_verb (the sampled verb)
        # rather than a raw index — gives the target heads a dense prefix signal.
        self.verb_embedding = nn.Embedding(NUM_VERBS, d_model)
        # Head T conditions on [context, e_asset, e_verb] (3*d_model), routed.
        self.head_target = TargetHead(d_model=d_model)

        # Value head: NON-autoregressive, pooled context only -> scalar in [-1,1].
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))

        # Build-hull exploration (see hull_explore.py). Plain attributes, not
        # parameters: off unless a trainer sets them on the learner, and not in
        # the state_dict. Stats count act() build decisions since last reset.
        self.hull_explore_eps = 0.0
        self.hull_explore_mode = "policy"
        self.hull_explore_stats = None
        self.last_hull_explored = False
        # Greedy (argmax) action selection for evaluation rollouts. Plain
        # attribute, off by default; training rollouts always sample.
        self.greedy = False

    def _pick(self, dist) -> torch.Tensor:
        """Sample from ``dist``, or take its argmax when ``self.greedy``."""
        if getattr(self, "greedy", False):
            return dist.probs.argmax(dim=-1)
        return dist.sample()

    def _explore_hull(self, dist, legal: torch.Tensor, t: torch.Tensor):
        """Epsilon-uniform over legal hulls. ``legal`` (R, K) bool, ``t`` (R,)
        sampled from ``dist``. Returns (target, stored log-prob, explored (R,) bool)."""
        eps = float(getattr(self, "hull_explore_eps", 0.0) or 0.0)
        if eps <= 0.0:
            return t, dist.log_prob(t), torch.zeros_like(t, dtype=torch.bool)
        legal = legal.to(t.device)
        explored = torch.rand(t.shape[0], device=t.device) < eps
        uniform = torch.multinomial(legal.float(), 1).squeeze(1)
        t = torch.where(explored, uniform, t)
        lp = dist.log_prob(t)
        if getattr(self, "hull_explore_mode", "policy") == "mixture":
            n = legal.sum(dim=1).clamp(min=1).float()
            lp = torch.log((1.0 - eps) * lp.exp() + eps / n)
        return t, lp, explored

    def _count_hulls(self, targets, explored) -> None:
        stats = getattr(self, "hull_explore_stats", None)
        if stats is None:
            return
        from battleboats.envs.action_masks import SHIP_TYPE_ORDER
        from battleboats.training.hull_explore import record_build
        from battleboats.training.selfplay_purchases import hull_name

        for t, e in zip(targets, explored):
            record_build(stats, hull_name(SHIP_TYPE_ORDER[int(t)]), bool(e))

    # --- Encoder ---------------------------------------------------------------
    def encode(self, tokens: torch.Tensor, pad_mask: torch.Tensor, globals=None):
        """tokens: (B, N, token_dim)   pad_mask: (B, N) bool, True = real token.

        ``globals`` is ``(B, globals_dim)`` (or omitted, then zeros). It is
        projected to a single token and prepended for the encoder only, so
        attention can read cash and the other board-wide features. Returned
        ``embeddings`` stay ``(B, N, d_model)`` in ActionMasks index order.

        Returns (embeddings (B, N, d_model), context (B, d_model)).
        Context is a masked mean-pool over the global token and every real
        entity token, so the verb and value heads see cash directly.
        """
        B = tokens.shape[0]
        entity = self.proj(tokens)
        if globals is None:
            g_in = tokens.new_zeros(B, self.globals_dim)
        else:
            g_in = globals.to(device=tokens.device, dtype=tokens.dtype)
            if g_in.dim() == 1:
                g_in = g_in.unsqueeze(0)
            if g_in.shape[0] == 1 and B > 1:
                g_in = g_in.expand(B, -1)
        x = torch.cat([self.global_proj(g_in).unsqueeze(1), entity], dim=1)
        enc_pad = torch.cat([pad_mask.new_ones((B, 1)), pad_mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=~enc_pad)

        embeddings = x[:, 1:, :]
        m = enc_pad.unsqueeze(-1)
        pooled = (x * m).sum(dim=1) / enc_pad.sum(dim=1, keepdim=True).clamp(min=1)
        return embeddings, pooled

    def _with_skill(self, context: torch.Tensor, skill_idx, batch: int) -> torch.Tensor:
        """Add the skill one-hot (as an embedding) to the pooled context."""
        if self.skill_count <= 0:
            return context
        if skill_idx is None:
            idx = torch.zeros(batch, dtype=torch.long, device=context.device)
        elif isinstance(skill_idx, int):
            idx = torch.full((batch,), int(skill_idx), dtype=torch.long, device=context.device)
        else:
            idx = skill_idx.to(device=context.device, dtype=torch.long).view(-1)
            if idx.numel() == 1 and batch > 1:
                idx = idx.expand(batch)
        return context + self.skill_embed(idx)

    def plan_logits(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, d_model) -> (B, plan_types) unmasked buy-plan logits."""
        if self.plan_types <= 0:
            raise RuntimeError("this policy has no plan head (plan_types=0)")
        return self.plan_head(context)

    def value(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, d_model) -> V(s): (B,) in [-1, 1].

        - Use `self.value_head(context)` to map the board summary to one raw score
          of shape (B, 1).
        - Use `torch.tanh(...)` on it so that the output is squashed into [-1, 1],
          matching the mcts_root_value label range (see [[project-value-target]]).
          Do NOT stack a ReLU before the tanh — that one-sided saturation was the
          SimpleMLP bug.
        - Use `.squeeze(-1)` so that the shape is (B,), not (B, 1) — otherwise
          MSELoss against (B,) targets silently broadcasts to a wrong (B, B) loss.
        """

        raw_score = self.value_head(context)
        return torch.tanh(raw_score).squeeze(-1)

    # --- Rollout (sequential sampling) -----------------------------------------
    @torch.no_grad()
    def act(self, tokens: torch.Tensor, pad_mask: torch.Tensor, masks, skill_idx=None, globals=None):
        """One action for ONE state (rollout). `masks` carries the engine's
        legality info; suggested contract (an object/dict the env builds):
            masks.asset            : (1, N) bool  — selectable assets (Head A)
            masks.verbs_for(asset) : (1, NUM_VERBS) bool — legal verbs given asset
            masks.target_for(asset, verb) : sub-head mask (directions / ship types
                                            / enemy candidates (1, N_enemy) + enemy_emb)

        Sequence (§7 inference):
          1. embeddings, context = encode(...)
          2. asset: logits = head_asset(context, embeddings, masks.asset);
             dist = Categorical(logits=...); asset_idx = dist.sample();
             lp_a = dist.log_prob(asset_idx). e_asset = embeddings[:, asset_idx].
          3. verb: cond = cat([context, e_asset]); logits = head_verb(cond, verb_mask);
             sample -> verb_idx, lp_v. e_verb = verb_embedding(verb_idx).
          4. target: if VERB_NAMES[verb_idx] in VERBS_WITH_TARGET:
                 cond = cat([context, e_asset, e_verb]); route via head_target;
                 sample -> target_idx, lp_t.
             else: target_idx = None, lp_t = 0.
          5. joint_logprob = lp_a + lp_v + lp_t;  v = value(context).
        Return whatever the rollout buffer needs: the triple, joint_logprob, v.
        (no_grad: rollout collection doesn't backprop; PPO backprops through
        evaluate_actions on the stored data instead.)

        ROLLOUT GOTCHAS (these are where it actually breaks):
        - dist comes from `masked_categorical(logits)`, NOT from a head class. The
          heads make logits; masked_categorical makes the distribution.
        - Everything is batch-first with B=1 here, so tensors carry a leading
          (1, ...) axis and asset_idx is shape (B,), not a scalar.
        - Pull e_asset by a BATCH GATHER, not Python indexing:
              e_asset = embeddings[torch.arange(B), asset_idx]   # (B, d_model)
          `embeddings[:, asset_idx]` is the wrong axis and will bite you at B>1.
        - cond plumbing is just concatenation on the feature axis:
              verb_cond   = torch.cat([context, e_asset], dim=-1)          # (B, 2*d)
              e_verb      = self.verb_embedding(verb_idx)                  # (B, d)
              target_cond = torch.cat([context, e_asset, e_verb], dim=-1)  # (B, 3*d)
        - Routing needs a Python str: `VERB_NAMES[verb_idx.item()]` (verb_idx is a
          tensor). Only call head_target when that name is in VERBS_WITH_TARGET.
        - For the no-target verbs, make lp_t a TENSOR so the sum stays a tensor:
          `lp_t = torch.zeros(B, device=...)`, not the int 0, and target_idx = None.
        - act() returns INDICES (asset_idx, verb_idx, target_idx), not an Action
          object. The env owns the index→ship_id / index→tile mapping and builds
          the actual core/actions.py dataclass — see [[project-battleboats]] (env
          owns masking + translation, engine owns rules).
        """
        # B = how many boards at once. Live rollout is B=1, but we keep the batch
        # axis explicit so the exact same code path also runs batched.
        if self.action_order == "verb_first":
            return self._act_verb_first(tokens, pad_mask, masks, skill_idx, globals)
        B = tokens.shape[0]
        if globals is None:
            globals = getattr(masks, "globals", None)

        # One encoder pass yields BOTH things the heads need: per-entity embeddings
        # (the pointer head scores these) and the pooled board summary `context`
        # (the categorical + value heads consume this). Never re-encode mid-action.
        embeddings, context = self.encode(tokens, pad_mask, globals)
        context = self._with_skill(context, skill_idx, B)

        # ----- Factor 1: ASSET — "which of my entities acts?" --------------------
        # Pointer head scores every entity by q·eᵢ; masks.asset sets illegal ones to
        # -inf so they can't be chosen.
        asset_logits = self.head_asset(context, embeddings, masks.asset)
        asset_dist = masked_categorical(asset_logits)  # logits -> distribution
        asset_idx = self._pick(asset_dist)  # (B,) chosen entity index
        lp_a = asset_dist.log_prob(asset_idx)  # (B,) log π(asset | s)
        # Gather the chosen entity's embedding to FEED the next head (prefix-feeding).
        # arange(B) pairs each board b with ITS choice asset_idx[b] -> row b, col idx.
        e_asset = embeddings[torch.arange(B), asset_idx]  # (B, d_model)

        # ----- Factor 2: VERB — "what should that entity do?" --------------------
        # Concatenating e_asset onto the context is what makes this log π(verb | s,
        # asset) rather than log π(verb | s): the verb logits now depend on WHICH
        # asset got picked. That conditioning is the whole point of an autoregressive
        # policy.
        verb_cond = torch.cat([context, e_asset], dim=-1)  # (B, 2*d_model)
        verb_logits = self.head_verb(verb_cond, masks.verbs_for(asset_idx))
        verb_dist = masked_categorical(verb_logits)
        verb_idx = self._pick(verb_dist)  # (B,) chosen verb index
        lp_v = verb_dist.log_prob(verb_idx)  # (B,) log π(verb | s, asset)
        e_verb = self.verb_embedding(verb_idx)  # (B, d_model) verb as a vector

        # ----- Factor 3: TARGET — "the object of the verb" -----------------------
        # The target's TYPE depends on the verb (enemy / direction / ship type / none),
        # so Head T routes to a per-verb sub-head. Rollout samples one action at a
        # time, so we can branch on the scalar verb name (verb_idx is a (B,)=(1,)
        # tensor here -> .item()).
        verb_name = VERB_NAMES[verb_idx.item()]
        if verb_name in VERBS_WITH_TARGET:
            # Condition on the FULL prefix (asset AND verb): log π(target | s, a, v).
            target_cond = torch.cat([context, e_asset, e_verb], dim=-1)  # (B, 3*d_model)
            # One legality mask per sub-head. For `attack` it's an (B, N) mask over the
            # entity embeddings (True only for visible enemies in range — the same
            # pointer pattern as Head A); for move/build_* it's an (B, K) mask over the
            # fixed option set. Signature matches evaluate_actions: (verb_name, asset_idx).
            target_mask = masks.target_for(verb_name, asset_idx)
            # head_target dispatches on verb_name: the attack sub-head points over
            # `embeddings`; the categorical sub-heads ignore them and use target_cond.
            target_logits = self.head_target(verb_name, target_cond, target_mask, embeddings)
            target_dist = masked_categorical(target_logits)
            target_idx = self._pick(target_dist)  # (B,)
            lp_t = target_dist.log_prob(target_idx)  # (B,) log π(target | s, a, v)
            self.last_hull_explored = False
            if verb_name == "build_ship":
                legal = target_mask.reshape(B, -1)
                target_idx, lp_t, explored = self._explore_hull(target_dist, legal, target_idx)
                self.last_hull_explored = bool(explored.any())
                self._count_hulls(target_idx.tolist(), explored.tolist())
        else:
            # capture/load/unload/endturn have an implicit-or-no target: nothing to
            # sample, and this factor contributes log-prob 0. Keep lp_t a TENSOR of
            # zeros (not the int 0) so the sum below stays a (B,) tensor.
            target_idx = None
            lp_t = torch.zeros(B, device=tokens.device)

        # Joint log-prob is the SUM of the three factor log-probs — this is exactly
        #   log π(a,v,t | s) = log π(a|s) + log π(v|s,a) + log π(t|s,a,v)
        # and it's the single number PPO treats as "the log-prob of this action."
        joint_lp = lp_a + lp_v + lp_t  # (B,)

        # Return INDICES (the env maps them back to ship_id / tile and constructs the
        # real core/actions.py dataclass), plus the joint log-prob and V(s) for the
        # rollout buffer. target_idx is None for no-target verbs — store a sentinel
        # like -1 if your buffer needs everything tensor-shaped.
        value = self.value(context)  # (B,)
        return asset_idx, verb_idx, target_idx, joint_lp, value

    @torch.no_grad()
    def act_batch(self, tokens: torch.Tensor, pad_mask: torch.Tensor, masks_list, skill_idx=None, globals=None):
        """``act`` for B states at once (rollout).

        ``tokens`` is ``(B, N_max, token_dim)`` padded, ``pad_mask`` ``(B, N_max)``
        and ``masks_list`` holds one single-state masks object per row (the
        ``ActionMasks`` contract: ``.asset`` ``(1, n)``, ``.verbs_for``,
        ``.target_for``). The target head is routed per row by grouping rows on
        the sampled verb, like ``evaluate_actions``, so no ``.item()`` branch.
        Sampling order (asset, verb, then target groups) matches ``act``, so a
        B=1 call draws the same action as ``act`` under the same seed.

        Returns a dict: asset_idx, verb_idx, target_idx (B,) long with -1 for
        no-target verbs, logp (B,), value (B,), and the per-row masks used
        (asset_masks, verb_mask, target_masks) for the rollout buffer.
        """
        if self.action_order != "asset_first":
            raise NotImplementedError("act_batch supports action_order='asset_first' only")
        B, N = tokens.shape[0], tokens.shape[1]
        dev = tokens.device
        embeddings, context = self.encode(tokens, pad_mask, globals)
        context = self._with_skill(context, skill_idx, B)

        asset_rows = [m.asset[0] for m in masks_list]
        asset_mask = torch.zeros(B, N, dtype=torch.bool, device=dev)
        for i, row in enumerate(asset_rows):
            asset_mask[i, : row.shape[0]] = row
        asset_dist = masked_categorical(self.head_asset(context, embeddings, asset_mask))
        asset_idx = self._pick(asset_dist)
        lp_a = asset_dist.log_prob(asset_idx)
        e_asset = embeddings[torch.arange(B, device=dev), asset_idx]
        assets = asset_idx.tolist()

        verb_mask = torch.cat([m.verbs_for(a) for m, a in zip(masks_list, assets)], dim=0).to(dev)
        verb_dist = masked_categorical(self.head_verb(torch.cat([context, e_asset], dim=-1), verb_mask))
        verb_idx = self._pick(verb_dist)
        lp_v = verb_dist.log_prob(verb_idx)
        e_verb = self.verb_embedding(verb_idx)
        verbs = verb_idx.tolist()

        target_cond = torch.cat([context, e_asset, e_verb], dim=-1)
        target_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        lp_t = torch.zeros(B, device=dev)
        target_masks = [None] * B
        hull_explored = torch.zeros(B, dtype=torch.bool, device=dev)
        for verb_name in VERBS_WITH_TARGET:
            v = VERB_TO_IDX[verb_name]
            rows = [i for i in range(B) if verbs[i] == v]
            if not rows:
                continue
            per_row = [masks_list[i].target_for(verb_name, assets[i])[0] for i in rows]
            if verb_name == "attack":
                sub_mask = torch.zeros(len(rows), N, dtype=torch.bool, device=dev)
                for j, row in enumerate(per_row):
                    sub_mask[j, : row.shape[0]] = row
            else:
                sub_mask = torch.stack(per_row).to(dev)
            r = torch.tensor(rows, dtype=torch.long, device=dev)
            sub_emb = embeddings[r] if verb_name == "attack" else None
            dist = masked_categorical(self.head_target(verb_name, target_cond[r], sub_mask, sub_emb))
            t = self._pick(dist)
            if verb_name == "build_ship":
                t, lp, explored = self._explore_hull(dist, sub_mask, t)
                hull_explored[r] = explored
            else:
                lp = dist.log_prob(t)
            target_idx[r] = t
            lp_t[r] = lp
            for j, i in enumerate(rows):
                target_masks[i] = per_row[j]

        return {
            "asset_idx": asset_idx,
            "verb_idx": verb_idx,
            "target_idx": target_idx,
            "logp": lp_a + lp_v + lp_t,
            "value": self.value(context),
            "asset_masks": asset_rows,
            "verb_mask": verb_mask,
            "target_masks": target_masks,
            "hull_explored": hull_explored,
        }

    # --- PPO update (parallel re-evaluation of stored actions) -----------------
    def evaluate_actions(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor,
        asset_idx: torch.Tensor,
        verb_idx: torch.Tensor,
        target_idx: torch.Tensor,
        masks,
        skill_idx=None,
        globals=None,
        return_factors: bool = False,
    ):
        """Re-score a BATCH of stored (asset, verb, target) triples under the
        CURRENT policy. Returns (joint_logprob (B,), entropy (B,), value (B,)).

        With ``return_factors=True``, also returns a dict of per-factor entropies
        (``ent_asset``, ``ent_verb``, ``ent_target``), each (B,). Used by the
        hull-head entropy bonus in ``ppo_update``.

        This is the PPO workhorse: joint_logprob feeds the probability ratio
        r = exp(logprob_new - logprob_old) in the clipped objective; entropy feeds
        the exploration bonus; value feeds the value loss + advantage. NO sampling
        — use the stored indices.

        Build it as the parallel mirror of act():
          - encode once; gather e_asset via the stored asset_idx; e_verb via
            verb_embedding(verb_idx).
          - run head_asset / head_verb on the whole batch -> Categorical ->
            log_prob(stored_idx) and .entropy().
          - target factor is the hard part: rows have DIFFERENT verbs routing to
            DIFFERENT sub-heads. Group rows by verb and evaluate each sub-head on
            its group, scatter results back; rows whose verb has no target
            contribute log-prob 0 and entropy 0. (See TargetHead.forward note.)
          - joint_logprob = lp_a + lp_v + lp_t (sum the per-factor entropies too).
        Mask polarity / -inf handling identical to the rollout path — reuse the
        same masked-logits helpers so train and rollout can't silently diverge.

        `target_idx` is the STORED target index per row; for no-target verbs the
        buffer stores a sentinel (e.g. -1). We never read those rows (their verb
        isn't in VERBS_WITH_TARGET), so the sentinel is harmless.
        """
        B = tokens.shape[0]
        if globals is None:
            globals = getattr(masks, "globals", None)
        embeddings, context = self.encode(tokens, pad_mask, globals)
        context = self._with_skill(context, skill_idx, B)
        if self.action_order == "verb_first":
            return self._evaluate_verb_first(
                embeddings, context, asset_idx, verb_idx, target_idx, masks, return_factors
            )

        # --- Asset factor: score the batch, then read off the STORED idx's log-prob
        # (and entropy). No sampling — the action already happened during rollout.
        asset_logits = self.head_asset(context, embeddings, masks.asset)
        asset_dist = masked_categorical(asset_logits)
        lp_a = asset_dist.log_prob(asset_idx)  # (B,)
        ent_a = asset_dist.entropy()  # (B,)
        e_asset = embeddings[torch.arange(B), asset_idx]  # (B, d_model)

        # --- Verb factor (conditioned on the stored asset).
        verb_cond = torch.cat([context, e_asset], dim=-1)
        verb_logits = self.head_verb(verb_cond, masks.verbs_for(asset_idx))
        verb_dist = masked_categorical(verb_logits)
        lp_v = verb_dist.log_prob(verb_idx)  # (B,)
        ent_v = verb_dist.entropy()  # (B,)
        e_verb = self.verb_embedding(verb_idx)  # (B, d_model)

        # --- Target factor: THE batching wrinkle. Rows carry different verbs, which
        # route to different sub-heads with different output widths — so we can't run
        # one head over the whole batch. Strategy: GROUP BY VERB. For each target-verb
        # present, select its rows, run that sub-head on the group, and scatter the
        # per-row log-prob / entropy back. Rows whose verb has no target keep 0.
        target_cond = torch.cat([context, e_asset, e_verb], dim=-1)  # (B, 3*d_model)
        lp_t = torch.zeros(B, device=tokens.device)
        ent_t = torch.zeros(B, device=tokens.device)
        for verb_name in VERBS_WITH_TARGET:
            rows = (verb_idx == VERB_TO_IDX[verb_name]).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            sub_mask = masks.target_for(verb_name, asset_idx)[rows]  # (R, K)
            sub_emb = embeddings[rows] if verb_name == "attack" else None
            logits = self.head_target(verb_name, target_cond[rows], sub_mask, sub_emb)
            dist = masked_categorical(logits)
            lp_t[rows] = dist.log_prob(target_idx[rows])  # (R,)
            ent_t[rows] = dist.entropy()  # (R,)

        # Joint log-prob and entropy are SUMS over the three independent factors
        # (independent → joint entropy is additive too). Value is state-only.
        joint_logprob = lp_a + lp_v + lp_t  # (B,)
        entropy = ent_a + ent_v + ent_t  # (B,)
        value = self.value(context)  # (B,)
        if return_factors:
            return joint_logprob, entropy, value, {
                "ent_asset": ent_a,
                "ent_verb": ent_v,
                "ent_target": ent_t,
                "context": context,
            }
        return joint_logprob, entropy, value


    # --- Verb-first factorization ------------------------------------------------
    def _vf_asset_logits(self, verb_name: str, cond2, embeddings, mask):
        head = self.vf_move_asset if verb_name == "move" else self.vf_asset
        return head(cond2, embeddings, mask)

    def _vf_target_logits(self, verb_name: str, cond3, mask, embeddings):
        if verb_name == "move":
            return self.vf_move_target(cond3, mask)
        return self.head_target(verb_name, cond3, mask, embeddings)

    @staticmethod
    def _rows_by_move(verb_idx: torch.Tensor):
        is_move = verb_idx == MOVE_VERB
        return (
            ("move", is_move.nonzero(as_tuple=True)[0]),
            ("other", (~is_move).nonzero(as_tuple=True)[0]),
        )

    def _act_verb_first(self, tokens, pad_mask, masks, skill_idx, globals):
        """act() for action_order='verb_first' (B=1 rollout): verb, then asset, then target."""
        B = tokens.shape[0]
        if globals is None:
            globals = getattr(masks, "globals", None)
        embeddings, context = self.encode(tokens, pad_mask, globals)
        context = self._with_skill(context, skill_idx, B)
        verb_dist = masked_categorical(self.vf_verb(context, masks.verbs_any()))
        verb_idx = self._pick(verb_dist)
        lp_v = verb_dist.log_prob(verb_idx)
        e_verb = self.verb_embedding(verb_idx)
        verb_name = VERB_NAMES[verb_idx.item()]
        cond2 = torch.cat([context, e_verb], dim=-1)
        asset_dist = masked_categorical(self._vf_asset_logits(verb_name, cond2, embeddings, masks.assets_for(verb_idx)))
        asset_idx = self._pick(asset_dist)
        lp_a = asset_dist.log_prob(asset_idx)
        e_asset = embeddings[torch.arange(B), asset_idx]
        self.last_hull_explored = False
        if verb_name in VERBS_WITH_TARGET:
            cond3 = torch.cat([context, e_asset, e_verb], dim=-1)
            target_mask = masks.target_for(verb_name, asset_idx)
            target_dist = masked_categorical(self._vf_target_logits(verb_name, cond3, target_mask, embeddings))
            target_idx = self._pick(target_dist)
            lp_t = target_dist.log_prob(target_idx)
            if verb_name == "build_ship":
                legal = target_mask.reshape(B, -1)
                target_idx, lp_t, explored = self._explore_hull(target_dist, legal, target_idx)
                self.last_hull_explored = bool(explored.any())
                self._count_hulls(target_idx.tolist(), explored.tolist())
        else:
            target_idx = None
            lp_t = torch.zeros(B, device=tokens.device)
        return asset_idx, verb_idx, target_idx, lp_v + lp_a + lp_t, self.value(context)

    def _evaluate_verb_first(self, embeddings, context, asset_idx, verb_idx, target_idx, masks, return_factors):
        """evaluate_actions() for action_order='verb_first' (parallel, stored triples)."""
        B = embeddings.shape[0]
        dev = embeddings.device
        verb_dist = masked_categorical(self.vf_verb(context, masks.verbs_any()))
        lp_v = verb_dist.log_prob(verb_idx)
        ent_v = verb_dist.entropy()
        e_verb = self.verb_embedding(verb_idx)
        cond2 = torch.cat([context, e_verb], dim=-1)
        asset_mask = masks.assets_for(verb_idx)
        lp_a = torch.zeros(B, device=dev)
        ent_a = torch.zeros(B, device=dev)
        for name, rows in self._rows_by_move(verb_idx):
            if rows.numel() == 0:
                continue
            dist = masked_categorical(self._vf_asset_logits(name, cond2[rows], embeddings[rows], asset_mask[rows]))
            lp_a[rows] = dist.log_prob(asset_idx[rows])
            ent_a[rows] = dist.entropy()
        e_asset = embeddings[torch.arange(B, device=dev), asset_idx]
        cond3 = torch.cat([context, e_asset, e_verb], dim=-1)
        lp_t = torch.zeros(B, device=dev)
        ent_t = torch.zeros(B, device=dev)
        for verb_name in VERBS_WITH_TARGET:
            rows = (verb_idx == VERB_TO_IDX[verb_name]).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            sub_mask = masks.target_for(verb_name, asset_idx)[rows]
            sub_emb = embeddings[rows] if verb_name == "attack" else None
            dist = masked_categorical(self._vf_target_logits(verb_name, cond3[rows], sub_mask, sub_emb))
            lp_t[rows] = dist.log_prob(target_idx[rows])
            ent_t[rows] = dist.entropy()
        joint = lp_v + lp_a + lp_t
        entropy = ent_v + ent_a + ent_t
        value = self.value(context)
        if return_factors:
            return joint, entropy, value, {
                "ent_asset": ent_a,
                "ent_verb": ent_v,
                "ent_target": ent_t,
                "context": context,
                "lp_verb": lp_v,
                "lp_asset": lp_a,
                "lp_target": lp_t,
            }
        return joint, entropy, value

    @torch.no_grad()
    def greedy_verb_first(self, tokens, pad_mask, globals, masks):
        """Free-running greedy (asset, verb, target) for verb_first, batched."""
        B = tokens.shape[0]
        dev = tokens.device
        embeddings, context = self.encode(tokens, pad_mask, globals)
        context = self._with_skill(context, 0, B)
        v_hat = self.vf_verb(context, masks.verbs_any()).argmax(dim=-1)
        e_verb = self.verb_embedding(v_hat)
        cond2 = torch.cat([context, e_verb], dim=-1)
        amask = masks.assets_for(v_hat)
        a_hat = torch.zeros(B, dtype=torch.long, device=dev)
        for name, rows in self._rows_by_move(v_hat):
            if rows.numel():
                a_hat[rows] = self._vf_asset_logits(name, cond2[rows], embeddings[rows], amask[rows]).argmax(dim=-1)
        e_asset = embeddings[torch.arange(B, device=dev), a_hat]
        cond3 = torch.cat([context, e_asset, e_verb], dim=-1)
        t_hat = torch.full((B,), -1, dtype=torch.long, device=dev)
        for verb_name in VERBS_WITH_TARGET:
            rows = (v_hat == VERB_TO_IDX[verb_name]).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            sub_mask = masks.target_for(verb_name, a_hat)[rows]
            sub_emb = embeddings[rows] if verb_name == "attack" else None
            t_hat[rows] = self._vf_target_logits(verb_name, cond3[rows], sub_mask, sub_emb).argmax(dim=-1)
        return a_hat, v_hat, t_hat


def masked_categorical(logits: torch.Tensor, mask: Optional[torch.Tensor] = None):
    """logits: (B, K)   mask: optional (B, K) bool, True = legal.
    Returns a torch.distributions.Categorical over K options.

    - If `mask` is given, use `logits.masked_fill(~mask, float('-inf'))` so that
      illegal entries become zero-probability — so neither sampling nor log_prob
      can ever pick or credit an illegal action.
    - Use `assert mask.any(dim=-1).all()` FIRST (when masking) so that a row with
      no legal option fails LOUDLY here, instead of silently producing NaNs (a
      softmax over an all-`-inf` row is NaN). `endturn` is meant to keep every row
      non-empty; this assert is the tripwire for when it doesn't.
    - Return `torch.distributions.Categorical(logits=masked_logits)`.

    Centralizing here means act() (which calls `.sample()`) and evaluate_actions()
    (which calls `.log_prob(stored_idx)` + `.entropy()`) share ONE masking path —
    the usual source of train-vs-rollout divergence.
    """
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))
    # Tripwire that works whether the head pre-masked or we just did: every row must
    # keep at least one finite logit, else softmax over all -inf gives silent NaNs.
    assert torch.isfinite(logits).any(dim=-1).all(), "row with no legal option -> NaN"
    # validate_args=False skips torch's per-call constraint checks; the
    # tripwire above already covers the case that matters here.
    return Categorical(logits=logits, validate_args=False)


def set_dropout(policy: nn.Module, p: float) -> None:
    """Set every dropout rate in ``policy`` (nn.Dropout modules and the
    attention dropout float) to ``p``. Weights are untouched, so any
    checkpoint loads the same way and saved configs record the new rate."""
    for module in policy.modules():
        if isinstance(module, nn.Dropout):
            module.p = float(p)
        elif isinstance(module, nn.MultiheadAttention):
            module.dropout = float(p)
