"""Truthfully identified passive responsibility-TD-off evaluation, using existing observers."""
from __future__ import annotations

from .qmix_event_telemetry import EventEvaluationTelemetry, validate_event_telemetry


class ResponsibilityEvaluationTelemetry(EventEvaluationTelemetry):
    """Same factual observer, with the distinct supervision-only identity."""

    def to_record(self):
        record = super().to_record()
        record.update(schema="qmix_responsibility_off_factual_telemetry.v1",
            route_event_supervision_mode="event_q_on_v1",
            responsibility_td_supervision_mode="responsibility_td_off_v1", tx_pair_supervision_mode="paired_q_on_v1",
            boundary="Passive new responsibility-TD-off frozen records; no recovered historical responsibility-TD-on behavior")
        if self.config.training.qmix.responsibility_td_supervision_mode == "uniform_td_on_v1":
            record.update(schema="qmix_uniform_td_factual_telemetry.v1",
                responsibility_td_supervision_mode="uniform_td_on_v1",
                boundary="Passive uniform auxiliary TD evaluation; original factual lifecycle attribution retained")
        return record


def validate_responsibility_telemetry(telemetry_records, episode_records):
    """Check treatment identity, then reuse unchanged factual accounting checks."""
    structural_records = []
    for row in telemetry_records:
        mode=row.get("responsibility_td_supervision_mode")
        expected={"responsibility_td_off_v1":"qmix_responsibility_off_factual_telemetry.v1",
                  "uniform_td_on_v1":"qmix_uniform_td_factual_telemetry.v1"}
        if (mode not in expected or row.get("schema") != expected.get(mode)
                or row.get("route_event_supervision_mode") != "event_q_on_v1"
                or row.get("tx_pair_supervision_mode") != "paired_q_on_v1"):
            raise ValueError("responsibility TD telemetry treatment identity differs")
        # Normalize only a temporary shallow view for the historical structural
        # validator. The persisted data and original input retain Responsibility-off identity.
        structural_records.append({**row, "schema": "qmix_event_off_factual_telemetry.v1",
                                   "route_event_supervision_mode": "event_q_off_v1"})
    return validate_event_telemetry(structural_records, episode_records)
