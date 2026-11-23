import time
import random
import litellm

# LiteLLM එකේ default noisy banner එක නවත්තනවා
litellm.suppress_debug_info = True


class BudgetExceededError(Exception):
    pass


class ModelRouter:
    def __init__(self, models: list[str], budget_cap_usd: float = 0.60, max_retries: int = 2):
        self.models = models
        self.budget_cap_usd = budget_cap_usd
        self.max_retries = max_retries
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        if self.total_cost_usd >= self.budget_cap_usd:
            raise BudgetExceededError(
                f"Budget cap reached (${self.total_cost_usd:.4f} / ${self.budget_cap_usd:.2f})."
            )

        last_error = None

        for model in self.models:
            for attempt in range(self.max_retries):
                try:
                    kwargs = {"model": model, "messages": messages, "timeout": 30}
                    if tools:
                        kwargs["tools"] = tools
                        kwargs["tool_choice"] = "auto"

                    response = litellm.completion(**kwargs)

                    # Token සහ Cost ගණනය කරනවා
                    usage = getattr(response, "usage", None)
                    if usage:
                        self.total_tokens += getattr(usage, "total_tokens", 0)
                    try:
                        cost = litellm.completion_cost(completion_response=response)
                        self.total_cost_usd += float(cost)
                    except Exception:
                        pass

                    return response

                except Exception as e:
                    last_error = e
                    short_err = str(e).splitlines()[0][:120]
                    print(f"  [Router] {model} retry {attempt + 1}/{self.max_retries} ({short_err})")
                    time.sleep((1.5 ** attempt) + random.uniform(0, 0.3))

        raise RuntimeError(f"All providers failed. Last error: {last_error}")