from __future__ import annotations

from pydantic import BaseModel

from openai.types.responses.parsed_response import (
    ParsedResponse,
    ParsedResponseOutputMessage,
    ParsedResponseOutputText,
)


class SearchResults(BaseModel):
    matches: list[str]

    def __len__(self) -> int:
        return len(self.matches)


def test_output_parsed_returns_empty_model_with_len() -> None:
    """Falsy __len__ must not hide a successfully parsed empty result."""
    parsed = SearchResults(matches=[])
    assert not parsed  # truthiness is False because of __len__

    response = ParsedResponse[SearchResults].construct(
        id="resp_example",
        created_at=0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ParsedResponseOutputMessage[SearchResults].construct(
                id="msg_example",
                role="assistant",
                status="completed",
                type="message",
                content=[
                    ParsedResponseOutputText[SearchResults].construct(
                        type="output_text",
                        text='{"matches":[]}',
                        annotations=[],
                        parsed=parsed,
                    )
                ],
            )
        ],
        parallel_tool_calls=False,
        tools=[],
        tool_choice="auto",
    )

    assert response.output_parsed is parsed
    assert response.output_parsed == SearchResults(matches=[])
