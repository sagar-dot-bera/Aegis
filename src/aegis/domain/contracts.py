"""Provider-neutral types. No provider SDKs belong in this module."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

AIR_VERSION = 1


class Capability(StrEnum):
    TEXT = "text"
    BUFFERED = "buffered"
    STREAMING = "streaming"
    SYSTEM = "system_messages"
    MAX_TOKENS = "max_output_tokens"
    TEMPERATURE = "temperature"
    TOP_P = "top_p"
    STOP = "stop_sequences"
    USAGE = "usage"
    STRUCTURED = "structured_output"
    OPENAI_REASONING = "openai_reasoning"
    GEMINI_THINKING = "gemini_thinking"
    GEMINI_SAFETY = "gemini_safety"
    ANTHROPIC_CACHE = "anthropic_cache"
    TOOLS = "tools"
    MULTIMODAL = "multimodal"


RequiredCapabilities = frozenset[Capability]
TEXT_CAPABILITIES = frozenset(
    {
        Capability.TEXT,
        Capability.BUFFERED,
        Capability.SYSTEM,
        Capability.MAX_TOKENS,
        Capability.TEMPERATURE,
        Capability.TOP_P,
        Capability.STOP,
    }
)


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    supported: frozenset[Capability]


@dataclass(frozen=True, slots=True)
class ProviderExtensions:
    openai_reasoning_effort: Literal["low", "medium", "high"] | None = None
    gemini_thinking_budget: int | None = None
    anthropic_cache: Literal["ephemeral"] | None = None

    def __post_init__(self) -> None:
        if self.openai_reasoning_effort not in (None, "low", "medium", "high"):
            raise ValueError("Unsupported reasoning effort")
        budget = self.gemini_thinking_budget
        if budget is not None and (
            type(budget) is not int or not -1 <= budget <= 32768
        ):
            raise ValueError("Invalid thinking budget")
        if self.anthropic_cache not in (None, "ephemeral"):
            raise ValueError("Unsupported cache control")


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: tuple[str, ...] = ()
    # Immutable provenance. Null is the source protocol's unset value, not a
    # command to set a different provider's defaults.
    explicit_nulls: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()
    response_format: Literal["text"] | None = None


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    STOP_SEQUENCE = "stop_sequence"
    SAFETY = "content_filter"
    TOOL_CALL = "tool_calls"
    PROVIDER_ERROR = "provider_error"
    UNKNOWN = "unknown"


class StreamEventType(StrEnum):
    CONTENT = "content"
    DONE = "done"
    MESSAGE_START = "message_start"
    BLOCK_START = "content_block_start"
    BLOCK_END = "content_block_end"
    USAGE = "usage_update"
    ERROR = "error"


class PrivacyAction(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    TOKENIZE = "tokenize"
    LOCAL_ONLY = "local_only"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class RequestContext:
    request_id: str
    application_id: str
    user_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class ContentBlock:
    text: str
    kind: Literal["text"] = "text"

    def __post_init__(self) -> None:
        if self.kind != "text" or not isinstance(self.text, str):
            raise ValueError("Unsupported content block")


@dataclass(frozen=True, slots=True, init=False)
class Message:
    role: str
    blocks: tuple[ContentBlock, ...]
    content: str

    def __init__(
        self,
        role: str,
        content: str | None = None,
        *,
        blocks: tuple[ContentBlock, ...] = (),
    ) -> None:
        if role not in {"system", "user", "assistant"}:
            raise ValueError("Unsupported message role")
        if not blocks and content is not None:
            blocks = (ContentBlock(content),)
        if (
            type(blocks) is not tuple
            or not 1 <= len(blocks) <= 128
            or any(type(block) is not ContentBlock for block in blocks)
            or not any(block.text for block in blocks)
        ):
            raise ValueError("A message requires text blocks")
        joined = "".join(block.text for block in blocks)
        if content is not None and content != joined:
            raise ValueError("Inconsistent message content")
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "content", joined)


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    model: str
    messages: tuple[Message, ...]
    stream: bool = False
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: tuple[str, ...] = ()
    extensions: ProviderExtensions = ProviderExtensions()
    explicit_nulls: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()
    response_format: Literal["text"] | None = None
    include_stream_usage: bool | None = None
    version: int = AIR_VERSION

    def __post_init__(self) -> None:
        limit = self.max_output_tokens
        if (
            type(self.version) is not int
            or self.version != AIR_VERSION
            or not isinstance(self.model, str)
            or not 1 <= len(self.model) <= 256
            or type(self.messages) is not tuple
            or not 1 <= len(self.messages) <= 128
            or any(type(message) is not Message for message in self.messages)
            or sum(len(message.content) for message in self.messages) > 100_000
            or type(self.stream) is not bool
            or self.include_stream_usage is not None
            and (type(self.include_stream_usage) is not bool or not self.stream)
            or limit is not None
            and (type(limit) is not int or limit < 1)
            or type(self.stop_sequences) is not tuple
            or len(self.stop_sequences) > 4
            or any(
                not isinstance(stop, str) or not 1 <= len(stop) <= 1024
                for stop in self.stop_sequences
            )
            or type(self.extensions) is not ProviderExtensions
            or self.response_format not in (None, "text")
        ):
            raise ValueError("Invalid AIR request")
        for value, maximum in ((self.temperature, 2), (self.top_p, 1)):
            if value is not None and (
                type(value) not in (float, int) or not 0 <= value <= maximum
            ):
                raise ValueError("Invalid AIR sampling configuration")
        if (
            type(self.explicit_nulls) is not frozenset
            or not self.explicit_nulls
            <= {"max_output_tokens", "temperature", "top_p", "stop_sequences"}
            or type(self.defaulted) is not frozenset
            or not self.defaulted <= {"max_output_tokens"}
        ):
            raise ValueError("Invalid AIR generation provenance")

    @property
    def generation(self) -> GenerationConfig:
        return GenerationConfig(
            self.max_output_tokens,
            self.temperature,
            self.top_p,
            self.stop_sequences,
            self.explicit_nulls,
            self.defaulted,
            self.response_format,
        )

    @property
    def required_capabilities(self) -> RequiredCapabilities:
        features = {
            Capability.TEXT,
            Capability.STREAMING if self.stream else Capability.BUFFERED,
        }
        conditions = {
            Capability.SYSTEM: any(
                message.role == "system" for message in self.messages
            ),
            Capability.MAX_TOKENS: self.max_output_tokens is not None,
            Capability.TEMPERATURE: self.temperature is not None,
            Capability.TOP_P: self.top_p is not None,
            Capability.STOP: bool(self.stop_sequences),
            Capability.USAGE: self.include_stream_usage,
            Capability.OPENAI_REASONING: self.extensions.openai_reasoning_effort
            is not None,
            Capability.GEMINI_THINKING: self.extensions.gemini_thinking_budget
            is not None,
            Capability.ANTHROPIC_CACHE: self.extensions.anthropic_cache is not None,
        }
        return frozenset(
            features | {feature for feature, needed in conditions.items() if needed}
        )


@dataclass(frozen=True, slots=True)
class PreparedInferenceRequest:
    """Internal request payload after local privacy preparation."""

    request: InferenceRequest
    context: RequestContext
    policy_fingerprint: str
    allowed_destinations: frozenset[str]
    signature: bytes


@dataclass(frozen=True, slots=True)
class EntitySpan:
    start: int
    end: int
    entity_type: str
    confidence: float
    categories: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class DestinationConstraints:
    allowed_destinations: frozenset[str]


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    action: PrivacyAction
    destinations: DestinationConstraints


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    streaming: bool = False
    tools: bool = False


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    alias: str
    provider: str
    capabilities: ModelCapabilities


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    total_tokens: int | None = None
    cache_creation_input_tokens: int | None = None

    @property
    def complete(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    model: str
    content: str
    usage: Usage | None = None
    finish_reason: str = "stop"
    message_id: str | None = None
    provider_model: str | None = None
    blocks: tuple[ContentBlock, ...] = ()
    stop_sequence: str | None = None


@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: str
    content: str = ""
    usage: Usage | None = None
    finish_reason: str = "stop"
    block_index: int = 0
    message_id: str | None = None
    stop_sequence: str | None = None


@dataclass(frozen=True, slots=True)
class InferenceError:
    code: str
    message: str
    status: int = 500


GatewayError = InferenceError
