"""Process-local aggregate counters without request contents or identifiers."""

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(slots=True)
class Telemetry:
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0
    duration_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    routing_decisions: int = 0
    routing_duration_seconds: float = 0.0
    estimated_cost: Decimal = Decimal(0)
    costed_requests: int = 0
    provider_attempts: int = 0
    usage_incomplete: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    operational: Counter[str] = field(default_factory=Counter)

    def count(self, metric: str, amount: int = 1) -> None:
        self.operational[metric] += amount

    def render(self) -> str:
        return (
            "# HELP aegis_inference_requests_total Completed inference requests by outcome.\n"
            "# TYPE aegis_inference_requests_total counter\n"
            f'aegis_inference_requests_total{{outcome="success"}} {self.succeeded}\n'
            f'aegis_inference_requests_total{{outcome="failure"}} {self.failed}\n'
            f'aegis_inference_requests_total{{outcome="cancelled"}} {self.cancelled}\n'
            "# HELP aegis_inference_duration_seconds_total Total completed inference duration.\n"
            "# TYPE aegis_inference_duration_seconds_total counter\n"
            f"aegis_inference_duration_seconds_total {self.duration_seconds:.9f}\n"
            "# HELP aegis_reported_tokens_total Provider-reported token counts.\n"
            "# TYPE aegis_reported_tokens_total counter\n"
            f'aegis_reported_tokens_total{{direction="input"}} {self.input_tokens}\n'
            f'aegis_reported_tokens_total{{direction="output"}} {self.output_tokens}\n'
            f'aegis_reported_tokens_total{{direction="reasoning_subset"}} {self.reasoning_tokens}\n'
            f'aegis_reported_tokens_total{{direction="cached_input_subset"}} {self.cached_input_tokens}\n'
            "# TYPE aegis_provider_usage_records_total counter\n"
            f'aegis_provider_usage_records_total{{status="complete"}} {self.provider_attempts - self.usage_incomplete}\n'
            f'aegis_provider_usage_records_total{{status="incomplete"}} {self.usage_incomplete}\n'
            "# HELP aegis_routing_decisions_total Completed routing decisions.\n"
            "# TYPE aegis_routing_decisions_total counter\n"
            f"aegis_routing_decisions_total {self.routing_decisions}\n"
            "# HELP aegis_routing_duration_seconds_total Time spent ordering eligible models.\n"
            "# TYPE aegis_routing_duration_seconds_total counter\n"
            f"aegis_routing_duration_seconds_total {self.routing_duration_seconds:.9f}\n"
            "# HELP aegis_estimated_cost_total Estimated cost in configured currency units.\n"
            "# TYPE aegis_estimated_cost_total counter\n"
            f"aegis_estimated_cost_total {self.estimated_cost}\n"
            "# HELP aegis_costed_requests_total Requests with a complete cost estimate.\n"
            "# TYPE aegis_costed_requests_total counter\n"
            f"aegis_costed_requests_total {self.costed_requests}\n"
            + "".join(
                f"# TYPE aegis_{metric} counter\naegis_{metric} {value}\n"
                for metric, value in sorted(self.operational.items())
            )
        )
