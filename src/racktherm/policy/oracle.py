"""Small-scale exhaustive correctness reference for planner behavior."""

from __future__ import annotations

from itertools import product
import math
from typing import Iterable, Mapping

from racktherm.model import Estimate, RackThermError
from racktherm.topology.graph import TopologySnapshot
from .planner import AirflowPlanner, PlannerConfig


def exhaustive_plan(
    snapshot: TopologySnapshot,
    estimates: Iterable[Estimate],
    current_airflow: Mapping[str, float],
    config: PlannerConfig | None = None,
) -> tuple[Mapping[str, float], float]:
    """Return the minimum-score feasible one-step assignment.

    This is intentionally exponential and limited to eight regions.  It is an
    independent reference for representative fixtures, not the production
    planner's fast path.
    """
    if len(snapshot.regions) > 8:
        raise RackThermError("exhaustive oracle is limited to eight regions")
    cfg = config or PlannerConfig()
    planner = AirflowPlanner(snapshot, cfg)
    by_region = {item.region_id: item for item in estimates}
    region_ids = tuple(sorted(snapshot.regions))
    choices: list[tuple[float, ...]] = []
    for region_id in region_ids:
        region = snapshot.regions[region_id]
        current = current_airflow[region_id]
        levels = tuple(
            level for level in cfg.levels
            if region.min_airflow <= level <= region.max_airflow and abs(level - current) <= cfg.max_step + 1e-12
        )
        if not levels:
            raise RackThermError(f"no legal discrete level for region: {region_id}")
        choices.append(levels)
    best: dict[str, float] | None = None
    best_score = math.inf
    for values in product(*choices):
        candidate = dict(zip(region_ids, values))
        if not _channels_feasible(snapshot, candidate):
            continue
        if any(
            by_region[region_id].confidence < cfg.low_confidence
            and candidate[region_id] < current_airflow[region_id]
            for region_id in region_ids
        ):
            continue
        score = planner.score(by_region, candidate, current_airflow)
        signature = tuple(candidate[key] for key in region_ids)
        best_signature = tuple(best[key] for key in region_ids) if best else ()
        if score < best_score - 1e-12 or (math.isclose(score, best_score) and signature < best_signature):
            best = candidate
            best_score = score
    if best is None:
        raise RackThermError("no feasible assignment exists")
    return best, best_score


def _channels_feasible(snapshot: TopologySnapshot, airflow: Mapping[str, float]) -> bool:
    for channel in snapshot.channels.values():
        demand = math.fsum(airflow[region] * weight for region, weight in channel.region_weights.items())
        if demand > channel.capacity + 1e-12:
            return False
    return True
