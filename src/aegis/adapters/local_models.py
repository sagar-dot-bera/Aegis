"""Explicit registry for local model adapters, separate from provider routing."""

from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path

from aegis.adapters.model_manifest import ModelManifest, load_manifest
from aegis.application.parallel_analysis import ComplexityClassifier
from aegis.application.ports import Detector


@dataclass(frozen=True, slots=True)
class LocalModelOptions:
    path: Path
    executor: Executor
    threads: int
    threshold: float = 0.5
    manifest_path: Path | None = None
    manifest: ModelManifest | None = None


class LocalModelRegistry:
    def __init__(
        self,
        detectors: Mapping[str, Callable[[LocalModelOptions], Detector]],
        classifiers: Mapping[str, Callable[[LocalModelOptions], ComplexityClassifier]],
    ) -> None:
        self._detectors = dict(detectors)
        self._classifiers = dict(classifiers)

    def detector(self, name: str, options: LocalModelOptions) -> Detector:
        if name not in self._detectors:
            raise ValueError("Unsupported privacy model adapter")
        return self._detectors[name](self._verified(name, options))

    def classifier(self, name: str, options: LocalModelOptions) -> ComplexityClassifier:
        if name not in self._classifiers:
            raise ValueError("Unsupported classifier model adapter")
        return self._classifiers[name](self._verified(name, options))

    @staticmethod
    def _verified(name: str, options: LocalModelOptions) -> LocalModelOptions:
        from dataclasses import replace

        if options.manifest_path is None:
            return options
        manifest = load_manifest(options.manifest_path, options.path, name)
        return replace(options, manifest=manifest)
