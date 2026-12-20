"""PhantomWiki tool calls: the documented tags and the formats Gemma writes instead."""
import pytest

from maskills.envs.phantomwiki.env import parse_call


def test_documented_tags_are_unchanged():
    text = "Plan.\n<read>Ann Lee; Bo Lee</read>\n<result>invented</result>"
    assert parse_call(text) == ("read", "Ann Lee; Bo Lee", "Plan.\n<read>Ann Lee; Bo Lee</read>")


@pytest.mark.parametrize("text, name, arg", [
    ("<|tool_call>call:read>Ann Lee; Bo Lee</call>", "read", "Ann Lee; Bo Lee"),
    ("<|tool_call>call:read>Ann Lee</<|tool_call>call:read>Bo Lee</read>", "read", "Ann Lee"),
    ('<|tool_call>call:read{NAME: "Ann Lee; Bo Lee"}<tool_call|>', "read", "Ann Lee; Bo Lee"),
    ('<|tool_call>call:read{names: ["Ann Lee", "Bo Lee"]}<tool_call|>', "read", "Ann Lee; Bo Lee"),
    ('<|tool_call>call:search{text:<|"|>son of Ann Lee<|"|>}<tool_call|>', "search", "son of Ann Lee"),
    ("<|tool_call>call:read(Ann Lee)<tool_call|>", "read", "Ann Lee"),
    ("<|tool_call>call:read;Ann Lee;Bo Lee</call>", "read", "Ann Lee;Bo Lee"),
    ("<|tool_call>search>son of Ann Lee</search>", "search", "son of Ann Lee"),
    ('<|tool_call>call:search> "son of Ann Lee" </call>', "search", "son of Ann Lee"),
    ('<|tool_call>call:search>son of "Ann Lee"</search>', "search", 'son of "Ann Lee"'),
    ("<|tool_call>call:read></call>", "read", ""),
    ("<call:search>rowing</call>", "search", "rowing"),
])
def test_native_calls(text, name, arg):
    assert parse_call(text) == (name, arg, f"<{name}>{arg}</{name}>")


@pytest.mark.parametrize("text", [
    "Ann Lee has two sons. I read both articles and call: it complete.",
    "The search for rowing returned Bo Lee.", "", "<FINAL_ANSWER>Bo Lee</FINAL_ANSWER>",
])
def test_reports_are_not_calls(text):
    assert parse_call(text) is None
