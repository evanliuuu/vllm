# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterable
from unittest.mock import MagicMock

import pytest

from tests.tool_parsers.utils import get_function_delta
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.dots_tool_parser import DotsToolParser


def _tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function={
            "name": name,
            "description": "test tool",
            "parameters": {"type": "object", "properties": properties},
        },
    )


def _request(tools: list[ChatCompletionToolsParam]) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        tool_choice="auto",
    )


def _stream(
    parser: DotsToolParser,
    chunks: Iterable[str],
    request: ChatCompletionRequest,
) -> list[DeltaMessage]:
    previous_text = ""
    messages: list[DeltaMessage] = []
    for chunk in chunks:
        current_text = previous_text + chunk
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            [],
            [],
            [],
            request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
    return messages


@pytest.fixture
def parser() -> DotsToolParser:
    return DotsToolParser(MagicMock())


def test_registered_in_tool_parser_manager() -> None:
    assert ToolParserManager.get_tool_parser("dots") is DotsToolParser


def test_non_stream_xml_converts_schema_types_and_resolves_ref(
    parser: DotsToolParser,
) -> None:
    tool = ChatCompletionToolsParam(
        type="function",
        function={
            "name": "set_location",
            "description": "Set location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"$ref": "#/$defs/Location"},
                    "days": {"type": "integer"},
                    "include_weather": {"type": "boolean"},
                },
                "$defs": {
                    "Location": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }
                },
            },
        },
    )
    request = _request([tool])
    text = (
        "ok<dots_function_call>"
        '<invoke name="set_location">'
        '<parameter name="location">{"city": "Shanghai"}</parameter>'
        '<parameter name="days">3</parameter>'
        '<parameter name="include_weather">true</parameter>'
        "</invoke>"
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert result.content == "ok"
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "set_location"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "location": {"city": "Shanghai"},
        "days": 3,
        "include_weather": True,
    }


def test_non_stream_supports_multiple_invokes_and_json_fallback(
    parser: DotsToolParser,
) -> None:
    tools = [
        _tool("search", {"query": {"type": "string"}}),
        _tool("open", {"id": {"type": "integer"}}),
    ]
    request = _request(tools)
    text = (
        "<dots_function_call>"
        '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
        '<invoke name="open"><parameter name="id">7</parameter></invoke>'
        "</dots_function_call>"
        '<dots_function_call>{"name":"search","arguments":{"query":"tables"}}'
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert [call.function.name for call in result.tool_calls] == [
        "search",
        "open",
        "search",
    ]
    assert [json.loads(call.function.arguments) for call in result.tool_calls] == [
        {"query": "chairs"},
        {"id": 7},
        {"query": "tables"},
    ]


def test_non_stream_unknown_tool_is_left_as_content(parser: DotsToolParser) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    text = (
        "<dots_function_call>"
        '<invoke name="ghost"><parameter name="query">chairs</parameter></invoke>'
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == text


def test_streaming_buffers_partial_marker_and_emits_all_complete_calls(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    chunks = [
        "visible<dots_func",
        (
            "tion_call>"
            '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
            "</dots_function_call>"
            "<dots_function_call>"
            '<invoke name="search"><parameter name="query">tables</parameter></invoke>'
            "</dots_function_call>"
        ),
    ]

    messages = _stream(parser, chunks, request)

    assert "".join(message.content or "" for message in messages) == "visible"
    calls = [call for message in messages for call in message.tool_calls]
    assert [call.index for call in calls] == [0, 1]
    assert [json.loads(get_function_delta(call).arguments or "") for call in calls] == [
        {"query": "chairs"},
        {"query": "tables"},
    ]


def test_streaming_filters_unknown_tools_and_surfaces_content(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    text = (
        "<dots_function_call>"
        '<invoke name="ghost"><parameter name="query">chairs</parameter></invoke>'
        "</dots_function_call>"
    )

    messages = _stream(parser, [text], request)

    assert len(messages) == 1
    assert messages[0].tool_calls == []
    assert "ghost" in (messages[0].content or "")
    assert parser._buffer == ""


def test_streaming_malformed_block_does_not_block_later_valid_call(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    messages = _stream(
        parser,
        [
            "<dots_function_call>garbage</dots_function_call>",
            (
                "<dots_function_call>"
                '<invoke name="search">'
                '<parameter name="query">chairs</parameter>'
                "</invoke></dots_function_call>"
            ),
        ],
        request,
    )

    assert messages[0].content == "garbage"
    assert messages[0].tool_calls == []
    assert messages[1].tool_calls[0].function is not None
    assert messages[1].tool_calls[0].function.name == "search"


def test_streaming_strips_stray_end_marker(parser: DotsToolParser) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    messages = _stream(parser, ["some text </dots_function_call>"], request)

    assert len(messages) == 1
    assert messages[0].content == "some text "
    assert messages[0].tool_calls == []


def test_streaming_flushes_partial_opening_marker_at_eof(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])

    messages = _stream(parser, ["answer <dots_func"], request)

    assert messages[0].content == "answer "
    assert parser.flush_pending_normal_text() == "<dots_func"
    assert parser.flush_pending_normal_text() == ""


def _nested_end_tag_cases() -> list[tuple[str, str]]:
    tag = DotsToolParser.tool_call_end_token
    json_text = (
        "<dots_function_call>\n"
        '{"name": "get_weather", "arguments": {"city": "prefix '
        + tag
        + ' suffix"}}\n</dots_function_call>\nDone.'
    )
    xml_text = (
        "<dots_function_call>\n"
        '<invoke name="get_weather"><parameter name="city">prefix '
        + tag
        + " suffix</parameter></invoke>\n"
        "</dots_function_call>\nDone."
    )
    escaped = (
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "say \\"'
        + tag
        + '\\" ok"}}</dots_function_call>'
    )
    return [
        (json_text, "prefix </dots_function_call> suffix"),
        (xml_text, "prefix </dots_function_call> suffix"),
        (escaped, 'say "</dots_function_call>" ok'),
    ]


def _weather_request() -> ChatCompletionRequest:
    return _request([_tool("get_weather", {"city": {"type": "string"}})])


def _streamed(parser: DotsToolParser, text: str, size: int | None) -> tuple[str, str]:
    chunks = (
        [text]
        if size is None
        else [text[i : i + size] for i in range(0, len(text), size)]
    )
    messages = _stream(parser, chunks, _weather_request())
    content = "".join(message.content or "" for message in messages)
    calls = [call for message in messages for call in message.tool_calls]
    arguments = "".join(get_function_delta(call).arguments or "" for call in calls)
    return content, arguments


@pytest.mark.parametrize(("text", "city"), _nested_end_tag_cases())
def test_non_stream_nested_end_tag(
    parser: DotsToolParser, text: str, city: str
) -> None:
    result = parser.extract_tool_calls(text, _weather_request())

    assert result.tools_called
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": city}


@pytest.mark.parametrize(("text", "city"), _nested_end_tag_cases())
@pytest.mark.parametrize("size", [1, 7, None])
def test_extract_agrees_with_stream_across_chunk_sizes(
    parser: DotsToolParser, text: str, city: str, size: int | None
) -> None:
    extracted = parser.extract_tool_calls(text, _weather_request())
    content, arguments = _streamed(parser, text, size)

    assert json.loads(extracted.tool_calls[0].function.arguments) == {"city": city}
    assert json.loads(arguments) == {"city": city}
    assert extracted.tool_calls[0].function.name == "get_weather"
    # Trailing prose is streaming-only until text after a call is kept.
    if text.endswith("Done."):
        assert content == "\nDone."


@pytest.mark.parametrize("size", [1, 7, None])
def test_unbalanced_quote_does_not_swallow_later_call(
    parser: DotsToolParser, size: int | None
) -> None:
    text = (
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "oops}'
        "</dots_function_call>"
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        "</dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert [json.loads(call.function.arguments) for call in result.tool_calls] == [
        {"city": "Paris"}
    ]
    _, arguments = _streamed(parser, text, size)
    assert json.loads(arguments) == {"city": "Paris"}


def test_stray_quote_in_xml_parameter(parser: DotsToolParser) -> None:
    text = (
        "<dots_function_call>"
        '<invoke name="get_weather"><parameter name="city">say "hi</parameter>'
        "</invoke></dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": 'say "hi'}
    _, arguments = _streamed(parser, text, 1)
    assert json.loads(arguments) == {"city": 'say "hi'}


def test_unclosed_parameter_does_not_swallow_later_call(parser: DotsToolParser) -> None:
    text = (
        "<dots_function_call>"
        '<invoke name="get_weather"><parameter name="city">nope</invoke>'
        "</dots_function_call>"
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        "</dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert {"city": "Paris"} in [
        json.loads(call.function.arguments) for call in result.tool_calls
    ]
    _, arguments = _streamed(parser, text, 1)
    assert '"Paris"' in arguments


def _xml_call(city: str) -> str:
    return (
        '<dots_function_call><invoke name="get_weather">'
        f'<parameter name="city">{city}</parameter></invoke>'
        "</dots_function_call>"
    )


@pytest.mark.parametrize(
    "city",
    ["a <parameters> b", "a <parameter b", "a </invoke> b"],
)
def test_xml_parameter_value_keeps_tag_lookalikes(
    parser: DotsToolParser, city: str
) -> None:
    text = _xml_call(city)
    result = parser.extract_tool_calls(text, _weather_request())
    assert result.tool_calls[0].function.name == "get_weather"
    # `</invoke>` inside a value still ends the invoke regex; the other two
    # look-alikes are ordinary parameter text and must round-trip.
    _, arguments = _streamed(parser, text, 1)
    if "</invoke>" not in city:
        assert json.loads(result.tool_calls[0].function.arguments) == {"city": city}
        assert json.loads(arguments) == {"city": city}
    else:
        # `_invoke_regex` stops at the first `</invoke>`, so the parameter
        # value is not recovered. Do not pin that decoded object.
        assert result.tools_called


def test_end_tag_before_invoke_close_is_not_the_block_end(
    parser: DotsToolParser,
) -> None:
    text = (
        '<dots_function_call><invoke name="get_weather">'
        '<parameter name="city">Paris</parameter>'
        "</dots_function_call></invoke></dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Paris"}
    _, arguments = _streamed(parser, text, 1)
    assert json.loads(arguments) == {"city": "Paris"}


def test_end_tag_inside_parameter_after_fake_invoke_close(
    parser: DotsToolParser,
) -> None:
    """A parameter value's `</invoke>` must not make the inner end tag win.

    Dropping the parameter-balance check closes the block there and leaks the
    rest of the value into the streamed text.
    """
    text = (
        '<dots_function_call><invoke name="get_weather">'
        '<parameter name="city">x </invoke> </dots_function_call> y</parameter>'
        "</invoke></dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert result.tools_called
    content, _arguments = _streamed(parser, text, 1)
    assert "y</parameter>" not in content


def test_streaming_releases_malformed_block_and_trailing_prose(
    parser: DotsToolParser,
) -> None:
    """A hard JSON error releases at the first end tag inside streaming deltas.

    The newline makes the unclosed string invalid, so the prose is not a
    value still open at the end of the buffer. Nothing is read from flush.
    """
    body = '{"name": "get_weather", "arguments": {"city": "oops}'
    prose = "\n" + ("x" * 4000)
    text = f"<dots_function_call>{body}</dots_function_call>{prose}"
    content, arguments = _streamed(parser, text, 1)

    assert arguments == ""
    assert content == body + prose
    assert parser._buffer == ""


def test_self_closing_parameter_does_not_swallow_the_block(
    parser: DotsToolParser,
) -> None:
    text = (
        '<dots_function_call><invoke name="get_weather">'
        '<parameter name="city">Paris</parameter>'
        '<parameter name="note"/>'
        "</invoke></dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Paris"}
    _, arguments = _streamed(parser, text, 1)
    assert json.loads(arguments) == {"city": "Paris"}


def test_unclosed_parameter_holds_trailing_text(parser: DotsToolParser) -> None:
    """An open parameter tag at the buffer end is not closed by the end token."""
    text = (
        '<dots_function_call><invoke name="get_weather">'
        '<parameter name="city">Paris'
        "</dots_function_call>\nDone."
    )
    content, arguments = _streamed(parser, text, 1)
    assert arguments == ""
    assert "Done." not in content


def test_parameters_word_is_not_a_parameter_tag(parser: DotsToolParser) -> None:
    """`<parameters>` after a value is text, not another open parameter tag."""
    text = (
        '<dots_function_call><invoke name="get_weather">'
        '<parameter name="city">Paris</parameter>'
        "<parameters>ignored"
        "</invoke></dots_function_call>"
    )
    result = parser.extract_tool_calls(text, _weather_request())
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Paris"}
    _, arguments = _streamed(parser, text, 1)
    assert json.loads(arguments) == {"city": "Paris"}


def test_end_tag_search_stays_bounded(parser: DotsToolParser, monkeypatch) -> None:
    """`raw_decode` runs for an end tag in the new tail, not for every delta.

    `json.loads` on a stripped body does not start with the wrapper, so those
    calls are not counted. The streamed body hides one end tag near the front
    and then a long city. Deleting the tail check decodes that city on every
    later delta; keeping it decodes when the hidden tag arrives and when the
    real closer arrives.
    """
    calls = 0
    real = json.JSONDecoder.raw_decode
    wrapper = DotsToolParser.tool_call_start_token

    def spy(self, s: str, idx: int = 0):
        nonlocal calls
        if s.startswith(wrapper):
            calls += 1
        return real(self, s, idx)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", spy)
    tag = DotsToolParser.tool_call_end_token
    dense = (
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "'
        + (tag + " ") * 40
        + 'end"}}</dots_function_call>'
    )
    result = parser.extract_tool_calls(dense, _weather_request())
    assert json.loads(result.tool_calls[0].function.arguments)["city"].endswith("end")
    assert calls == 1

    calls = 0
    city = tag + " " + ("A" * 2000)
    streamed = (
        "<dots_function_call>"
        '{"name": "get_weather", "arguments": {"city": "' + city + '"}}'
        "</dots_function_call>"
    )
    _, arguments = _streamed(parser, streamed, 1)
    assert json.loads(arguments)["city"] == city
    assert 1 <= calls < 30


def test_streaming_emits_complete_json_before_end_marker_without_duplication(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])

    messages = _stream(
        parser,
        [
            "<dots_function_call>",
            '{"name":"search","arguments":{"query":"chairs"}}',
            "</dots_function_call>",
        ],
        request,
    )

    calls = [call for message in messages for call in message.tool_calls]
    assert [get_function_delta(call).name for call in calls] == ["search", None]
    assert "".join(get_function_delta(call).arguments or "" for call in calls) == (
        '{"query": "chairs"}'
    )
    assert messages[-1].tool_calls == calls
