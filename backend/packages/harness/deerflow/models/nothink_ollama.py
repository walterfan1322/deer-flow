"""ChatOllama wrapper that always disables thinking mode.

Usage in config.yaml:
    use: deerflow.models.nothink_ollama:NoThinkChatOllama

The key issue: ChatOllama maps 'reasoning' kwarg → Ollama API 'think' param.
Simply setting reasoning=False on the class or in _generate/_agenerate kwargs
is not sufficient because _acreate_chat_stream builds its own kwargs internally.
We must override both _chat_params (to force think=False in the params dict)
and _acreate_chat_stream (to ensure reasoning=False reaches _chat_params).
"""

from typing import Any, AsyncIterator, Iterator, Mapping

from langchain_ollama import ChatOllama


class NoThinkChatOllama(ChatOllama):
    """ChatOllama that always disables thinking/reasoning mode.

    Prevents Qwen3 from wasting tokens on <think> tags that consume
    the response budget without producing visible content or tool calls.
    """

    # Force reasoning=False at the class level (Pydantic field)
    reasoning: bool = False

    def _chat_params(self, messages: Any, stop: Any = None, **kwargs: Any) -> dict:
        """Override to force think=False in the Ollama API request."""
        kwargs["reasoning"] = False
        params = super()._chat_params(messages, stop=stop, **kwargs)
        # Belt-and-suspenders: force think=False in the final params
        params["think"] = False
        return params

    async def _acreate_chat_stream(
        self,
        messages: Any,
        stop: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[Mapping[str, Any] | str]:
        """Override to ensure reasoning=False is passed through to _chat_params."""
        kwargs["reasoning"] = False
        async for resp in super()._acreate_chat_stream(messages, stop, **kwargs):
            yield resp

    def _create_chat_stream(
        self,
        messages: Any,
        stop: Any = None,
        **kwargs: Any,
    ) -> Iterator[Mapping[str, Any] | str]:
        """Override to ensure reasoning=False is passed through to _chat_params."""
        kwargs["reasoning"] = False
        yield from super()._create_chat_stream(messages, stop, **kwargs)
