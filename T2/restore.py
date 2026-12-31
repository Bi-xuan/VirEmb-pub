from .clock import Clock, build_flow
from .decoder import SparseObservation
from .niches import NeighborhoodEncoder
from .utils import numpy_tree


def restore(ck, device):
    config, prepared = ck["config"], numpy_tree(ck["prepared"])
    encoder = NeighborhoodEncoder(
        len(prepared["genes"]), config["width"], config["heads"], len(prepared["types"])
    ).to(device)
    encoder.load_state_dict(ck["encoder"])
    encoder.eval().requires_grad_(False)
    clock = Clock(len(prepared["genes"]), prepared["clock_branches"])
    clock.eval().requires_grad_(False)
    flow = build_flow(config, prepared, clock).to(device)
    flow.load_state_dict(ck["flow"])
    codec = None
    if ck["codec"] is not None:
        codec = SparseObservation(
            len(prepared["genes"]),
            prepared["clock_branches"],
            prepared["scale"],
            dim=64,
            max_expression=ck["codec_max_expression"],
        ).to(device)
        codec.load_state_dict(ck["codec"])
    return prepared, encoder, flow, codec
