"""drip: Fast, modular, physically-based hydrology playground in Rust with Python bindings."""

from ._drip import Model, ModelConfig, NeuralTrainer, schema
from .ai import calibrate
from . import ai

__version__ = "0.1.0"
__all__ = ["Model", "ModelConfig", "NeuralTrainer", "schema", "calibrate", "create_distributed_model", "ai"]


def create_distributed_model(
    config: ModelConfig,
    subbasins: list[dict],
    reaches: list[dict],
    lateral_connections: list[dict] | None = None,
    params: dict[str, float] | None = None,
) -> Model:
    """Create a multi-subbasin distributed model connected by a river network DAG."""
    subbasin_areas = []
    subbasin_to_reach = []
    for sb in subbasins:
        area_m2 = sb.get("area_m2", sb.get("area_km2", 1.0) * 1e6)
        subbasin_areas.append(float(area_m2))
        subbasin_to_reach.append(int(sb["reach_idx"]))

    downstreams = []
    lengths = []
    widths = []
    slopes = []
    for r in reaches:
        downstreams.append(r.get("downstream"))
        lengths.append(float(r.get("length_m", r.get("length_km", 5.0) * 1000.0)))
        widths.append(float(r.get("width_m", 15.0)))
        slopes.append(float(r.get("slope", 0.001)))

    lat_conns = []
    if lateral_connections:
        for c in lateral_connections:
            lat_conns.append((
                int(c["from"]),
                int(c["to"]),
                float(c.get("distance_m", 1000.0)),
                float(c.get("width_m", 500.0)),
                float(c.get("transmissivity_m2_s", 0.05)),
            ))

    model = Model.distributed(
        config=config,
        subbasin_areas_m2=subbasin_areas,
        subbasin_to_reach=subbasin_to_reach,
        downstream_reaches=downstreams,
        reach_lengths_m=lengths,
        reach_widths_m=widths,
        reach_slopes=slopes,
        lateral_connections=lat_conns if lat_conns else None,
    )

    if params:
        for k, v in params.items():
            model.set_param(k, float(v))

    return model
