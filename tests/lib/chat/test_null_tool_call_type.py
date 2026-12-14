from __future__ import annotations

from openai.lib.streaming.chat._completions import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk


def test_continuation_tool_call_with_explicit_null_type() -> None:
    """Pydantic-serialized gateways often send type/id as null on argument deltas (#4406)."""
    raw_chunks = [
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": None,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_n",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": ""},
                            }
                        ],
                    },
                }
            ],
        },
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": None,
                                "type": None,
                                "function": {"name": None, "arguments": '{"city": "Tokyo"}'},
                            }
                        ],
                    },
                }
            ],
        },
    ]

    state = ChatCompletionStreamState()
    for raw in raw_chunks:
        state.handle_chunk(ChatCompletionChunk.model_validate(raw))

    tool = state.get_final_completion().choices[0].message.tool_calls[0]
    assert tool.type == "function"
    assert tool.id == "call_n"
    assert tool.function.name == "get_weather"
    assert tool.function.arguments == '{"city": "Tokyo"}'
