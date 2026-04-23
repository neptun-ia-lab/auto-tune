import argparse
import json
import yaml
import subprocess
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

_JSON_SUFFIX = "\n\nRespond with ONLY a raw JSON object (no markdown fences, no prose)."


class ClaudeCodeChatModel(BaseChatModel):
    model: str = "claude-sonnet-4-6"

    @property
    def _llm_type(self) -> str:
        return "claude_code"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = next((m.content for m in messages if m.type == "system"), "")
        human = next((m.content for m in messages if m.type == "human"), "")
        # If kwargs has "schema", pass the schema to claude via CLI.
        # Quite a bit hacky, but such is life.
        schema_for_cli = None
        if "schema" in kwargs:
            schema_for_cli = json.dumps(kwargs["schema"].model_json_schema())

        result = subprocess.run(
            [
                "claude",
                "-p",
                human,
                "--system-prompt",
                system,
                "--model",
                self.model,
                "--output-format",
                "json",
                *(["--json-schema", schema_for_cli] if schema_for_cli else []),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"claude CLI failed (exit {result.returncode}):\n{result.stderr}"
            )
        envelope = json.loads(result.stdout)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=json.dumps(envelope["structured_output"]))
                )
            ]
        )

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def _invoke(messages: List[BaseMessage]) -> Any:
            patched = [
                SystemMessage(content=m.content + _JSON_SUFFIX)
                if m.type == "system"
                else m
                for m in messages
            ]
            text = self._generate(patched, schema=schema)
            text = text.generations[0].message.content
            parsed = json.loads(text.strip())
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                return schema(**parsed)
            return parsed

        return RunnableLambda(_invoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the ClaudeCodeChatModel.")
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to the config file"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    llm = ClaudeCodeChatModel(model=config["agent"]["model"])

    # Test basic integration with a sample convo (define a pydantic
    # model for the output!)
    class TestOutput(BaseModel):
        name: str
        age: int

    structured_llm = llm.with_structured_output(TestOutput)
    result: TestOutput = structured_llm.invoke(
        [
            SystemMessage(
                content="""
        You are a helpful assistant that provides user info.
        Always respond with a JSON object.
        """.replace("\n", " ").strip()
            ),
            HumanMessage(
                content="Give me a json with your name an any number as your age"
            ),
        ]
    )
    print("Parsed result:", result)
