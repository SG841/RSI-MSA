"""Rebuild a typed edit from its pre-trial state and the actual recorded response."""

from rsi.config import read_json
from rsi.llm_client import clean_response, exchange_markdown

from .library import menu, settings
from .policy import SYSTEM, decode, make_prompt, pilot_table, recover_prompt, uniform_choice


def check_trial(ar, node, cfg, docs):
    from audit import require

    i, pid = node["id"], node["parent_id"]
    folder, base = ar.folder(i), ar.folder(pid)
    state = settings((base / "recipe.py").read_text())
    past = ar.nodes[1:i]
    offers = menu(state, past)
    if cfg["proposal_study"] == "uniform":
        require(
            not node["n_repairs"] and not (folder / "exchanges.json").exists(), "uniform control"
        )
        prop = uniform_choice(cfg, i, state, offers)
        messages = []
    else:
        initial = make_prompt(
            cfg,
            ar.nodes[pid],
            read_json(base / "eval.json"),
            past,
            docs[node["strategy_version"]],
            state,
            offers,
            pilot_table(),
        )
        prompt = initial
        messages = read_json(folder / "exchanges.json")
        require(
            len(messages) == node["n_repairs"] + 1 <= cfg["loop"]["max_repairs"] + 1,
            "edit attempts",
        )
        for j, msg in enumerate(messages):
            kind = "repair" if j else "propose"
            require(
                msg["system"] == SYSTEM and msg["prompt"] == prompt and msg["kind"] == kind,
                f"#{i} typed {kind} input",
            )
            require(
                (folder / f"llm_{j}_{kind}.md").read_text() == exchange_markdown(msg),
                "edit transcript",
            )
            prop = decode(state, offers, clean_response(msg["response"]))
            failed = j + 1 < len(messages)
            ev = read_json(folder / (f"failed_{j}.json" if failed else "eval.json"))
            if prop.parse_error:
                require(
                    ev["error_type"] == "ParseError" and ev["error"] == prop.parse_error,
                    "bad edit parsing",
                )
            if failed:
                require(
                    (folder / f"failed_{j}.py").read_text() == prop.code, "failed compiled code"
                )
                require(
                    ev["status"] == "error" and ev["error_type"] == node["attempt_errors"][j],
                    "repair evidence",
                )
                prompt = recover_prompt(
                    initial, msg["response"], f"{ev['error_type']}: {ev['error']}"
                )
    require((folder / "recipe.py").read_text() == prop.code, f"#{i} compiled edit")
    if prop.parse_error:
        require(node["status"] == "invalid" and not node.get("op"), "invalid action")
    else:
        require(all(node[k] == v for k, v in prop.metadata.items()), "edit metadata")
    return messages
