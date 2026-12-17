# How Aether uses SLAI

Aether takes the server, token handshake, storage, configuration, web kit, start-up checks, client build and agent loading from `applications/tools`.
It adds nothing to `tools` and changes nothing under `src/`. The pattern follows Chronos and GangUP: guarded agents with time budgets and a circuit
breaker, a governed knowledge repository, SLAI's external learner, and a report of what really ran.

## One decision

`brain.SlaiBrain.decide_turn`, once per turn:

| Step | SLAI part | What it contributes | If it cannot run |
|------|-----------|---------------------|------------------|
| Tactics | `KnowledgeRepository` + `ScopedLexicalRetriever` | tactics whose conditions hold bias some styles | read from `data/tactics.json` |
| Conclusions | Reasoning Agent | forward chaining over facts of the position | the same inferences in Python |
| Feasible styles | Planning Agent (HTN) | a style with no plan is masked out | the same preconditions in Python |
| Opponent | (Aether) | how this opponent tends to answer, from this and earlier matches | — |
| Search | (Aether) | every turn available; the most promising are answered with the opponent's best reply | — |
| Playouts | Simulation Agent | Monte Carlo continuation of the candidate turns | skipped |
| Choice of style | External learner (`src/agents/learning`) | a learned residual on top of the evidence above | the evidence alone decides |
| Second opinion | Collaborative Agent | may veto a turn whose estimated chance of losing is at least 0.55 | a fixed threshold |
| Afterwards | Observability and Evaluation Agents | latency and fallback telemetry, in the background | dropped, and counted |
| End of match | Learning and Provenance Agents | one outcome signal; a tamper-evident audit record | reported as off |

Training also uses the **Optimization Agent** (tunes four groups of evaluation weights) and the **Experimentation Agent** (how large a difference a
sample of this size could show).

Guardrails come last: a winning turn is always taken, a turn that hands the opponent the match is not chosen while another examined turn avoids it,
and a choice far worse than the best one found is replaced. When a guardrail replaces the learner's choice the learner is told, so it is not
credited for what it did not choose.

The player never sees more than a person does: before searching or simulating, tiles beyond the two shown are reshuffled (`rules.public_view`).

## What "learns and adapts" means here

1. **Opponent model.** Every opposing turn is read as a style and counted, older turns fading. It changes which replies the search expects. It is
   saved per kind of opponent (`player`, `npc:<level>`, `slai`), so the next match starts from it. This adapts within a few turns.
2. **Policy.** SLAI's external learner (residual softmax, REINFORCE) chooses among five styles of play from 23 public features. It is rewarded for the
   result, with a small potential-based shaping term. It takes an optimiser step every few finished matches and is checkpointed. A checkpoint is only
   restored when its rules-and-features fingerprint matches.
3. **Evaluation weights.** `training tune` searches for better weights and saves them only if they also score better on matches not used to find them.

What the learner can change is deliberately narrow: it picks *which* of the searched answers to play. It cannot play an unsearched or illegal move.
That limits both the harm a bad policy can do and the gain a good one can bring.

## Honest reporting

Every stage is labelled `real`, `lite (reason)`, `off` or `not needed` in the SLAI tab and in each decision record. An agent that times out three
times is bypassed for a cool-down. Nothing is reported as used when it was not.

## Agents not used

| Agent | Why |
|-------|-----|
| Safety | GangUP's measurements (`applications/GangUP/docs/SLAI.md`) record that it blocked every game order set and took about 4 s a call. Legality here is decided by `rules.py`. |
| Adaptive | It drives its own environment loop; the external learner is SLAI's interface for an application that owns the game. |
| Spatial | Nothing to add on a fixed 5×5 grid whose geometry is the rules. |
| Quality | Needs its quality memory set up and judges artefacts, not moves. |
| Language, perception and the other agents | No text, speech or image input in this game. |

## Things to know about the SLAI checkout

* Aether changes its working directory to the SLAI folder, because several agents open files relative to it.
* Running the agents writes inside the checkout (SLAI's own behaviour): seen here were
  `src/agents/planning/models/heuristic_performance.joblib`, `data/governance/` and risk reports under `src/agents/evaluators/`.
* The Provenance Agent's store is pointed at Aether's data folder instead of the shared one in the checkout.
* The Reasoning Agent's automatic rule re-weighting is switched off for Aether's instance: these inferences are fixed statements about the game.
* Where the Governance Agent cannot start (it needs a signing key), SLAI says that the agents run without the central governance gate.
