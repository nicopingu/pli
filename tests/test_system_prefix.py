"""PLI 7.8.0: PLI_SYSTEM_PREFIX puts a served model's identity before the system message of chat requests."""

from pli.server.messages import normalize_messages, with_system_prefix


def test_no_prefix_changes_nothing():
    messages = [{"role": "user", "content": "hi"}]
    assert with_system_prefix(messages, "") is messages


def test_prefix_becomes_the_system_message_when_there_is_none():
    out = with_system_prefix(normalize_messages([{"role": "user", "content": "hi"}]), "You are the router.")
    assert out[0] == {"role": "system", "content": "You are the router."}
    assert out[1]["role"] == "user"


def test_prefix_goes_before_the_existing_system_text():
    messages = normalize_messages([{"role": "system", "content": "Be short."}, {"role": "user", "content": "hi"}])
    out = with_system_prefix(messages, "You are the router.")
    assert out[0]["content"] == "You are the router.\n\nBe short."
    assert messages[0]["content"] == "Be short."          # the caller's list is not changed


def test_prefix_before_a_system_message_made_of_parts():
    messages = [{"role": "system", "content": [{"type": "text", "text": "Be short."}]}, {"role": "user", "content": "hi"}]
    out = with_system_prefix(messages, "You are the router.")
    assert out[0]["content"][0] == {"type": "text", "text": "You are the router.\n\n"}
    assert out[0]["content"][1] == {"type": "text", "text": "Be short."}
