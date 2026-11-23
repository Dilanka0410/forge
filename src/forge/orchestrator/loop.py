from concurrent.futures import ThreadPoolExecutor
from forge.orchestrator.router import ModelRouter
from forge.tools.registry import TOOL_SCHEMAS, execute_tool
from forge.context.loader import load_forge_context, expand_at_mentions, compact_messages
from forge.state.session import save_session


class AgentLoop:
    def __init__(self, router: ModelRouter, max_turns: int = 15):
        self.router = router
        self.max_turns = max_turns

        project_context = load_forge_context()
        base_prompt = (
            "You are FORGE, an expert AI software engineering agent. "
            "Use the provided tools to read, search, and edit files accurately. "
            "Always Read a file before calling Edit or Write."
        )
        if project_context:
            base_prompt += f"\n\n## Project Memory (FORGE.md)\n{project_context}"

        self.messages: list[dict] = [{"role": "system", "content": base_prompt}]

    def run_turn(self, user_input: str) -> str:
        enriched_input = expand_at_mentions(user_input)
        self.messages.append({"role": "user", "content": enriched_input})

        # Context එක ගොඩක් දිග වැඩි නම් auto-compact කරනවා (FR-06)
        if sum(len(str(m)) for m in self.messages) > 30000:
            self.messages = compact_messages(self.messages, self.router)

        for _ in range(self.max_turns):
            try:
                response = self.router.chat(self.messages, tools=TOOL_SCHEMAS)
                msg = response.choices[0].message

                if getattr(msg, "tool_calls", None):
                    self.messages.append(msg.model_dump())
                    for tc in msg.tool_calls:
                        print(f"  [Tool Call] {tc.function.name}({tc.function.arguments})")

                    with ThreadPoolExecutor() as pool:
                        futures = [
                            (tc, pool.submit(execute_tool, tc.function.name, tc.function.arguments))
                            for tc in msg.tool_calls
                        ]
                        for tc, future in futures:
                            result = future.result()
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": result,
                                }
                            )
                    continue

                content = msg.content or ""
                self.messages.append({"role": "assistant", "content": content})
                save_session(self.messages, self.router.total_cost_usd, self.router.total_tokens)
                return content

            except KeyboardInterrupt:
                save_session(self.messages, self.router.total_cost_usd, self.router.total_tokens)
                return "[Interrupted by user]"

        save_session(self.messages, self.router.total_cost_usd, self.router.total_tokens)
        return "[Max turns limit reached]"