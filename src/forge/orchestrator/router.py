import time
import random
from litellm import completion, completion_cost


class BudgetExceededError(Exception):
    """Budget cap එක පැන්නම එන error එක."""
    pass


class ModelRouter:
    def __init__(self, models: list[str], budget_cap_usd: float = 0.60):
        self.models = models  # උදා: ["groq/llama-3.3-70b-versatile", "gemini/gemini-2.0-flash"]
        self.budget_cap_usd = budget_cap_usd
        self.total_cost_usd = 0.0
        self.total_tokens = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        # 1. Budget එක පැනලද බලනවා
        if self.total_cost_usd >= self.budget_cap_usd:
            raise BudgetExceededError(
                f"Budget cap reached: ${self.total_cost_usd:.4f} / ${self.budget_cap_usd:.2f}"
            )

        last_error = None
        # 2. එක provider කෙනෙක් fail වුණොත් අනිත් එක්කෙනාට යනවා (Failover)
        for model in self.models:
            for attempt in range(3):  # 3 පාරක් retry කරනවා
                try:
                    kwargs = {"model": model, "messages": messages}
                    if tools:
                        kwargs["tools"] = tools

                    response = completion(**kwargs)

                    # 3. Tokens සහ වියදම ගණන් හදනවා
                    usage = getattr(response, "usage", None)
                    if usage:
                        self.total_tokens += getattr(usage, "total_tokens", 0)
                    try:
                        self.total_cost_usd += completion_cost(completion_response=response)
                    except Exception:
                        pass  # Free/custom models වලට cost 0 විදිහට ගන්නවා

                    return response
                except Exception as e:
                    last_error = e
                    # 429 / 5xx error ආවොත් පොඩ්ඩක් ඉඳලා ආයේ try කරනවා (Jittered backoff)
                    sleep_time = (2**attempt) + random.uniform(0, 0.5)
                    time.sleep(sleep_time)

        raise RuntimeError(f"All providers failed. Last error: {last_error}")