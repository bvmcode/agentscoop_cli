"""An offline LangChain agent. The weather, moonset and token counts are fixtures."""

import json
import time
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import chain
from langchain_core.tools import tool

SITE = "Pine Ridge"
CLOUDS = {SITE: {"21:00": 2, "22:00": 5, "23:00": 30}}
MOONSET = {SITE: "21:35"}


class NightSky(BaseChatModel):
    """A local model that requests two tools, then picks the clearest moonless hour."""

    delay: float

    @property
    def _llm_type(self) -> str:
        return "night-sky"

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        results = {m.name: m.text for m in messages if isinstance(m, ToolMessage)}
        if not results:
            return AIMessage(
                content="I'll check the cloud forecast and moonset.",
                tool_calls=[
                    {"name": name, "args": {"site": SITE}, "id": name}
                    for name in ("cloud_cover", "moonset")
                ],
                usage_metadata={"input_tokens": 13, "output_tokens": 31, "total_tokens": 44},
            )

        clouds = json.loads(results["cloud_cover"])
        moonset = results["moonset"]
        best = min((hour for hour in clouds if hour > moonset), key=clouds.get)
        return AIMessage(
            content=(
                f"Try {SITE} at {best}. The moon sets at {moonset} "
                f"and cloud cover is just {clouds[best]}%."
            ),
            usage_metadata={"input_tokens": 89, "output_tokens": 23, "total_tokens": 112},
        )

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        time.sleep(0.7 * self.delay)
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(self, messages: list[BaseMessage], **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        reply = self._reply(messages)
        words = reply.text.split()
        for index, word in enumerate(words):
            time.sleep(0.14 * self.delay)
            last = index == len(words) - 1
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=word if index == 0 else f" {word}",
                    tool_calls=reply.tool_calls if last else [],
                    usage_metadata=reply.usage_metadata if last else None,
                    chunk_position="last" if last else None,
                )
            )


def run_demo(*, callbacks: list[BaseCallbackHandler] | None = None, delay: float = 1.0) -> str:
    """Run the sample. Use delay=0 to skip simulated network latency."""

    @tool
    def cloud_cover(site: str) -> dict[str, int]:
        """Look up hourly cloud cover as a percentage."""
        time.sleep(0.95 * delay)
        return CLOUDS[site]

    @tool
    def moonset(site: str) -> str:
        """Look up tonight's moonset in local time."""
        time.sleep(0.75 * delay)
        return MOONSET[site]

    tools = {t.name: t for t in (cloud_cover, moonset)}
    model = NightSky(delay=delay).with_config(run_name="night-sky")

    @chain
    def stargazing(question: str) -> str:
        request = HumanMessage(content=question)
        plan = model.invoke([request])
        observations = [tools[call["name"]].invoke(call) for call in plan.tool_calls]
        return "".join(chunk.text for chunk in model.stream([request, plan, *observations]))

    return stargazing.invoke(
        f"When should I go stargazing at {SITE} tonight?", config={"callbacks": callbacks}
    )


if __name__ == "__main__":
    print(run_demo())
