"""One client shared by proposal, error repair and strategy synthesis."""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter
from urllib.parse import urlparse

from .prompts import blocks
from .recipe_utils import mutate


def clean_response(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()


class ChatClient:
    def __init__(self, cfg, search_space=None, seed=0):
        self.cfg, self.space, self.seed = cfg, search_space, seed
        self.rng = random.Random(seed)
        self.faults = random.Random(seed + 1)
        self.counter = Counter()
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "seconds": 0.0}
        self.client = None
        if cfg["provider"] == "openai":
            import httpx
            from openai import OpenAI

            # A local service should never receive proxies from the user's shell.
            local = urlparse(cfg["base_url"]).hostname in {"localhost", "127.0.0.1", "::1"}

            self.client = OpenAI(
                base_url=cfg["base_url"],
                api_key=os.environ.get("RSI_API_KEY") or cfg["api_key"],
                timeout=cfg["timeout"],
                max_retries=0,
                http_client=httpx.Client(trust_env=False) if local else None,
            )
        elif cfg["provider"] != "mock":
            raise ValueError(cfg["provider"])

    def chat(self, system, prompt):
        kind = prompt.splitlines()[0].split(": ")[-1].lower()
        # Keep proposal seeds aligned even when the control does not call META.
        seed = (
            self.seed * 1000003
            + self.counter[kind] * 3
            + {"propose": 0, "repair": 1, "meta": 2}[kind]
        ) % (2**31 - 1)
        self.counter[kind] += 1
        self.usage["calls"] += 1
        start = time.monotonic()
        self.last = {
            "kind": kind,
            "system": system,
            "prompt": prompt,
            "seed": seed,
            "response": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "errors": [],
        }
        try:
            if self.client is None:
                raw = self._mock(kind, prompt)
            else:
                raw = self._complete(system, prompt, seed)
            self.last["response"] = raw
            return clean_response(raw)
        finally:
            self.last["seconds"] = time.monotonic() - start
            for k in ("prompt_tokens", "completion_tokens", "seconds"):
                self.usage[k] += self.last[k]

    def _complete(self, system, prompt, seed):
        from openai import APIConnectionError, APIStatusError

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.cfg["model"],
                    temperature=self.cfg["temperature"],
                    max_tokens=self.cfg["max_tokens"],
                    seed=seed,
                    extra_body=self.cfg.get("extra_body") or None,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                )
                choice = response.choices[0]
                self.last.update(model=response.model, finish_reason=choice.finish_reason)
                if response.usage:
                    self.last.update(
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                    )
                return choice.message.content or ""
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                self.last["errors"].append({"type": type(exc).__name__, "status_code": status})
                if attempt == 2 or (status and status < 500 and status not in (408, 409, 429)):
                    raise RuntimeError(
                        f"LLM service failed: {type(exc).__name__} ({status})"
                    ) from None
                time.sleep(10 * (attempt + 1))

    def _mock(self, kind, prompt):
        if kind == "meta":
            base = prompt.rsplit("## INCUMBENT STRATEGY\n", 1)[1].strip()
            rule = f"Window {self.counter[kind]}: check tensor shapes and prioritize an untried local edit."
            return f"```markdown\n{base}\n\n{rule}\n```"
        code = blocks(prompt, "python")[-1]
        bug = "    raise RuntimeError('mock bug')\n"
        if kind == "propose":
            code, updates = mutate(code, self.space, self.rng)
            if self.faults.random() < 0.15:
                code = re.sub(r"(def compute_loss\(.*?\):\n)", r"\1" + bug, code, count=1)
            metadata = {
                "category": "optimization",
                "hypothesis": "Offline mutation for flow testing",
                "change_summary": json.dumps(updates, sort_keys=True),
            }
        elif kind == "repair":
            code = code.replace(bug, "")
            metadata = json.loads(prompt.splitlines()[1].partition(": ")[2])
        else:
            raise ValueError(kind)
        return f"```json\n{json.dumps(metadata)}\n```\n```python\n{code.rstrip()}\n```"


def exchange_markdown(exchange):
    header = {k: v for k, v in exchange.items() if k not in ("prompt", "system", "response")}
    return (
        f"# {exchange['kind']}\n\n{json.dumps(header, ensure_ascii=False)}\n\n"
        f"## System\n\n{exchange['system']}\n\n## Prompt\n\n{exchange['prompt']}\n\n"
        f"## Raw response\n\n{exchange['response']}\n"
    )
