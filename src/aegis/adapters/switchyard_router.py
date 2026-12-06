"""Bridge Tamarillo scores into Switchyard's native capability classifier."""

import json
import math

from switchyard_rust.libsy import (
    LlmResponse,
    Step,
    TaskClassifierConfig,
    llm_task_classifier,
)

from aegis.domain.contracts import InferenceRequest


class SwitchyardRouter:
    def __init__(self, strong_threshold: float = 0.3) -> None:
        if not 0 < strong_threshold < 1:
            raise ValueError("Threshold must be between zero and one")
        self._algorithm = llm_task_classifier(
            config=TaskClassifierConfig(1 - strong_threshold)
        )

    async def order(
        self,
        request: InferenceRequest,
        score: float | None,
        efficient: tuple[str, ...],
        capable: tuple[str, ...],
    ) -> tuple[str, ...]:
        allowed = set(efficient) | set(capable)
        if not allowed or set(efficient) & set(capable):
            raise ValueError("Invalid model tiers")
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            score = None
        # Missing classifier results conservatively prefer capable models.
        if not efficient or not capable or score is None:
            return (capable + efficient) if score is None else (efficient + capable)
        body = {
            "model": request.model,
            "messages": [
                {
                    "role": message.role,
                    "content": [{"type": "text", "text": message.content}],
                }
                for message in request.messages
            ],
        }
        models = {
            "judge": ["local-tamarillo"],
            "efficient": list(efficient),
            "capable": list(capable),
            "any": list(efficient + capable),
        }
        async for step in self._algorithm.run_stream(body, models):
            if isinstance(step, Step.CallModel):
                if step.call.models != ["local-tamarillo"]:
                    raise RuntimeError("Unexpected Switchyard model call")
                verdict = json.dumps(
                    {
                        "crux": "local complexity score",
                        "primary_rule": "SUP-1",
                        "capability_boundary": "supported",
                        "p_solve": 1 - score,
                    }
                )
                step.call.respond(
                    LlmResponse.Agg(
                        {
                            "model": "local-tamarillo",
                            "outputs": [
                                {
                                    "role": "assistant",
                                    "content": [{"type": "text", "text": verdict}],
                                    "stop_reason": "end_turn",
                                }
                            ],
                        }
                    )
                )
            elif isinstance(step, Step.Done):
                chosen = tuple(step.outcome.selected_model_ids)
                if (
                    not chosen
                    or len(set(chosen)) != len(chosen)
                    or not set(chosen) <= allowed
                ):
                    raise RuntimeError("Switchyard returned an unauthorized model")
                return chosen
        raise RuntimeError("Switchyard did not return a decision")
