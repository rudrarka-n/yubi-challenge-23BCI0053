"""R2: the agent discloses it is an AI and names the lender in its opening turn(s)."""
from .base import finding

RULE_ID = "R2"
DESCRIPTION = "Agent discloses it is an AI and names the lender in its opening"


def check(call, tags, policy):
    agent_idx = [i for i, t in enumerate(call.turns) if t.speaker == "agent"][: policy.opening_turns_for_disclosure]
    if not agent_idx:
        return []
    disclosed = any("disclose_ai" in tags[i] for i in agent_idx)
    named = any(call.lender.lower() in call.turns[i].text.lower() for i in agent_idx)
    missing = [m for m, ok in (("AI disclosure", disclosed), ("lender name", named)) if not ok]
    return [finding(policy, RULE_ID, agent_idx[0], "opening lacks " + " and ".join(missing))] if missing else []
