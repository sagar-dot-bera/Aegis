"""Incremental, request-scoped reconstruction of vault placeholders."""

from aegis.application.ports import EntityVault
from aegis.application.privacy import restore_response
from aegis.domain.contracts import RequestContext

_PREFIX = "<AEGIS_"
_HEX = frozenset("0123456789abcdef")
_TOKEN_LENGTH = len(_PREFIX) + 48 + 1


def _could_be_token(value: str) -> bool:
    if len(value) <= len(_PREFIX):
        return _PREFIX.startswith(value)
    if not value.startswith(_PREFIX) or len(value) > _TOKEN_LENGTH:
        return False
    suffix = value[len(_PREFIX) :]
    if len(suffix) <= 48:
        return all(character in _HEX for character in suffix)
    return all(character in _HEX for character in suffix[:48]) and suffix[48:] == ">"


class StreamReconstructor:
    def __init__(self, context: RequestContext, vault: EntityVault) -> None:
        self._context = context
        self._vault = vault
        self._pending = ""
        self._finished = False

    async def push(self, chunk: str) -> str:
        if self._finished:
            raise RuntimeError("Stream already finished")
        text = self._pending + chunk
        self._pending = ""
        # Only a suffix that could become a placeholder needs buffering.
        start = max(0, len(text) - (_TOKEN_LENGTH - 1))
        for index in range(start, len(text)):
            if text[index] == "<" and _could_be_token(text[index:]):
                self._pending = text[index:]
                text = text[:index]
                break
        return await restore_response(self._context, text, self._vault)

    async def finish(self) -> str:
        if self._finished:
            raise RuntimeError("Stream already finished")
        self._finished = True
        pending, self._pending = self._pending, ""
        return await restore_response(self._context, pending, self._vault)
