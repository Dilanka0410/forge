from forge.orchestrator.router import ModelRouter


class AgentLoop:
    def __init__(self, router: ModelRouter, max_turns: int = 15):
        self.router = router
        self.max_turns = max_turns
        self.messages: list[dict] = [
            {
                "role": "system",
                "content": "You are FORGE, an expert AI software engineering assistant.",
            }
        ]

    def run_turn(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(self.max_turns):
            try:
                response = self.router.chat(self.messages)
                msg = response.choices[0].message
                content = msg.content or ""

                # Tool calls ආවොත් ඒවා run කරන කොටස අපි ඊළඟට (Day 2) මෙතනට දානවා
                self.messages.append({"role": "assistant", "content": content})
                return content

            except KeyboardInterrupt:
                # Ctrl+C / Interrupt වුණොත් crash නොවී ආරක්ෂිතව නවතිනවා
                return "[Interrupted by user]"

        return "[Max turns limit reached]"