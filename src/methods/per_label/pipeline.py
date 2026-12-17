"""Assemble one prediction from several fitted pipelines, choosing a source per label."""

import numpy as np

from data import TARGET_NAMES
from methods.base import DatasetPredictions


class PerLabelPipeline:
    """sources maps names to pipelines; label_sources maps each label to a source name."""

    def __init__(
        self,
        sources: dict,
        label_sources: dict[str, str],
        t0_source: str,
        t0_presence_source: str | None = None,
    ):
        presence_source = t0_presence_source or t0_source
        if set(label_sources) != set(TARGET_NAMES):
            raise ValueError("Choose one source for every label")
        if not set(label_sources.values()) | {t0_source, presence_source} <= set(
            sources
        ):
            raise ValueError("Every chosen source must be provided")
        self.sources = sources
        self.label_sources = label_sources
        self.t0_source = t0_source
        self.t0_presence_source = presence_source

    def predict(self, dataset) -> DatasetPredictions:
        needed = sorted(
            set(self.label_sources.values()) | {self.t0_source, self.t0_presence_source}
        )
        predictions = {name: self.sources[name].predict(dataset) for name in needed}
        reference = predictions[self.t0_source]
        presence_reference = predictions[self.t0_presence_source]
        identifiers = reference.identifiers

        scores = np.empty((len(identifiers), len(TARGET_NAMES)))
        labels = np.empty((len(identifiers), len(TARGET_NAMES)), dtype=np.int64)
        for column, label in enumerate(TARGET_NAMES):
            source = predictions[self.label_sources[label]]
            rows = {
                identifier: row for row, identifier in enumerate(source.identifiers)
            }
            order = [rows[identifier] for identifier in identifiers]
            source_column = source.target_names.index(label)
            scores[:, column] = source.scores[order, source_column]
            labels[:, column] = source.labels[order, source_column]

        return DatasetPredictions(
            scores=scores,
            labels=labels,
            target_names=TARGET_NAMES,
            identifiers=identifiers,
            t0=reference.t0,
            t0_scores=reference.t0_scores,
            t0_present=presence_reference.t0_present,
            t0_present_scores=presence_reference.t0_present_scores,
        )
