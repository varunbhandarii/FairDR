"""Run metrics on the gated per-event attribution: the headline ``x_u`` path.

``ForkedMetricsCalculator`` implements ``MetricsCalculator``: it tests each tenant's
indirect harm at each event against its placebos, gates it, and computes M1 to M6 and
the secondary measures with ``AS_j = sum over e of A*(j,e) / max(R_j, tau)``, where
``A*(j,e) = Ddir + R + G * I`` includes the never-gated residual.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.metrics.api import (
    AttributionRecord,
    DosePlaceboRecord,
    PlaceboRecord,
    ShakeRecord,
    TenantMetrics,
)
from fairdr.metrics.attribution import windows
from fairdr.metrics.core import (
    TAU_MS,
    WINDOW_MS,
    RunMetrics,
    run_metrics,
    tenant_metrics,
)
from fairdr.metrics.placebo import (
    GATES,
    PLACEBO_K,
    DoseTest,
    Gating,
    PooledRank,
    ShakenTest,
    TenantTest,
    dose_tests,
    gated_delay_ms,
    gated_out_share,
    pooled_ranks,
    shaken_tests,
    tenant_tests,
    ungated_pairs,
)
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import JobObservation, SimRecords


@dataclass(frozen=True, slots=True)
class ForkedMetrics:
    """Gated run metrics with every placebo test behind them."""

    run: RunMetrics
    tests: tuple[TenantTest, ...]
    pooled: tuple[PooledRank, ...]
    gated_out_share: Fraction | None
    shaken: tuple[ShakenTest, ...] = ()
    gate: str = "shaken"
    dose: tuple[DoseTest, ...] = ()


@dataclass(frozen=True, slots=True)
class ForkedMetricsCalculator:
    """The run's inputs; ``summarize`` follows the ``MetricsCalculator`` protocol."""

    jobs: tuple[JobSpec, ...]
    tenants: tuple[TenantSpec, ...]
    events: tuple[CurtailmentEvent, ...]
    horizon_ms: int
    window_ms: int | None = WINDOW_MS
    tau_ms: int = TAU_MS
    k: int = PLACEBO_K
    gate: str = "shaken"

    def evaluate(
        self,
        reference: Sequence[JobObservation],
        curtailed: SimRecords,
        observations: Sequence[JobObservation],
        attributions: Sequence[AttributionRecord],
        placebos: Sequence[PlaceboRecord],
        shakes: Sequence[ShakeRecord] = (),
        dose_placebos: Sequence[DosePlaceboRecord] = (),
    ) -> ForkedMetrics:
        """Gate with ``self.gate``: ``shaken`` (default), ``floor``, ``dose`` or ``none``,
        which gates every pair in (``A* = A + R``).

        All three tests are reported whatever the gate.
        """
        if self.gate not in GATES:
            raise ValueError(f"Unknown gate {self.gate!r}; use one of {GATES}")
        plan = windows(self.events, self.horizon_ms, self.window_ms)
        ends = {window.event_id: window.end_ms for window in plan}
        for record in attributions:
            if ends.get(record.event_id) != record.window_end_ms:
                raise ValueError(
                    f"Attribution row for event {record.event_id} has a different window end"
                )
        expected = {
            (event_id, job.job_id)
            for event_id, end_ms in ends.items()
            for job in self.jobs
            if job.submit_ms < end_ms
        }
        if {(record.event_id, record.job_id) for record in attributions} != expected:
            raise ValueError(
                "Attribution rows must cover each job submitted before each window end"
            )
        tests = tenant_tests(self.jobs, self.tenants, plan, attributions, placebos, k=self.k)
        shaken = shaken_tests(self.jobs, self.tenants, plan, attributions, shakes)
        dose = dose_tests(self.jobs, self.tenants, plan, attributions, dose_placebos, k=self.k)
        gating: tuple[Gating, ...] = {
            "shaken": shaken,
            "floor": tests,
            "dose": dose,
            "none": ungated_pairs(tests),
        }[self.gate]
        run = run_metrics(
            self.jobs,
            self.tenants,
            self.events,
            self.horizon_ms,
            reference,
            curtailed,
            observations,
            tau_ms=self.tau_ms,
            window_ms=self.window_ms,
            attributed_delay_ms=gated_delay_ms(self.jobs, attributions, gating),
        )
        return ForkedMetrics(
            run, tests, pooled_ranks(tests), gated_out_share(gating), shaken, self.gate, dose
        )

    def summarize(
        self,
        reference: tuple[JobObservation, ...],
        curtailed: SimRecords,
        observations: tuple[JobObservation, ...],
        attributions: tuple[AttributionRecord, ...],
        placebos: tuple[PlaceboRecord, ...],
        shakes: tuple[ShakeRecord, ...] = (),
        dose_placebos: tuple[DosePlaceboRecord, ...] = (),
    ) -> tuple[TenantMetrics, ...]:
        """Per-tenant rows whose ``attributed_slowdown`` is the gated ``x_u``.

        Every configured tenant gets a row; one without a finished exposure job has
        ``x_u = 0`` when its exposure set is empty and no bounded-slowdown mean.
        """
        metrics = self.evaluate(
            reference, curtailed, observations, attributions, placebos, shakes, dose_placebos
        )
        return tenant_metrics(metrics.run)
