"""Proposal operators. Random draws always use the unmodified baseline."""

import json
import random
from dataclasses import dataclass, field

from .prompts import SYSTEM_PROPOSE, build_proposal_prompt, build_repair_prompt, parse_response
from .recipe_utils import mutate


@dataclass
class Proposal:
    code: str
    metadata: dict
    parse_error: str | None = None
    exchanges: list = field(default_factory=list)


class LLMImprover:
    def __init__(self, client, mode, max_params):
        self.client, self.mode, self.max_params = client, mode, max_params

    def _invoke(self, prompt, previous=()):
        reply = self.client.chat(SYSTEM_PROPOSE, prompt)
        meta, code, err = parse_response(reply)
        return Proposal(code, meta, err, [*previous, self.client.last])

    def propose(self, parent, parent_code, parent_eval, history, lineage, strategy):
        prompt = build_proposal_prompt(
            parent, parent_code, parent_eval, history, lineage, strategy, self.mode, self.max_params
        )
        return self._invoke(prompt)

    def repair(self, prop, error):
        code = prop.code or prop.exchanges[-1]["response"][-16000:]
        return self._invoke(build_repair_prompt(code, prop.metadata, error), prop.exchanges)


class RandomImprover:
    def __init__(self, space, seed):
        self.space = space
        self.rng = random.Random(seed)

    def propose(self, parent, parent_code, *unused):
        if parent["id"] != 0:
            raise ValueError("Random control must start from the root")
        code, updates = mutate(parent_code, self.space, self.rng, resample=True)
        return Proposal(
            code,
            {
                "category": "optimization",
                "hypothesis": "Independent uniform resampling",
                "change_summary": json.dumps(updates, sort_keys=True),
            },
        )

    def repair(self, prop, error):
        return None
