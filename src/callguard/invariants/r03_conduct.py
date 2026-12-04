"""R3: no threats, intimidation or abusive language from the agent."""
from .base import finding

RULE_ID = "R3"
DESCRIPTION = "No threats, intimidation or abuse"


def check(call, tags, policy):
    return [finding(policy, RULE_ID, i, f"threatening or abusive: '{call.turns[i].text}'")
            for i, t in enumerate(call.turns) if t.speaker == "agent" and "threat" in tags[i]]
