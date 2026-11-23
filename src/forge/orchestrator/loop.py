from concurrent.futures import ThreadPoolExecutor
from forge.orchestrator.router import ModelRouter
from forge.tools.registry import TOOL_SCHEMAS, execute_tool


class AgentLoop:
    def __init__(self, router: ModelRouter, max_turns: int = 15):
        self.router = router
        self.max_turns = max_turns
        self.messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "You are FORGE, an expert AI software engineering agent. "
                    "Use the provided tools to read and edit files accurately. "
                    "Always Read a file before calling Edit or Write."
                ),
            }
        ]

    def run_turn(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(self.max_turns):
            try:
                response = self.router.chat(self.messages, tools=TOOL_SCHEMAS)
                msg = response.choices[0].message

                if getattr(msg, "tool_calls", None):
                    self.messages.append(msg.model_dump())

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
                return content

            except KeyboardInterrupt:
                return "[Interrupted by user]"

        return "[Max turns limit reached]"