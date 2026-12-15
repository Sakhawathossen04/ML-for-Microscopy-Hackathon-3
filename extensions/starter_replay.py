"""MIT, 2026 MicHack3 challenge contributors. See LICENSE-starter.txt."""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
@dataclass(frozen=True)
class Observation:
    image: np.ndarray
    view: str
    dwell_s: float
    accumulated_cost: float


class Replay:
    """Requests disclose only acquired images. Labels are absent from this API.

    Private loader is an interface boundary, not an adversarial security sandbox.
    Cost is sum of dwell microseconds × registered crop pixel count; it is a proxy.
    """

    def __init__(self, region, image_loader, budget=float("inf")):
        self.__roi = region["roi"]
        self.__loader = image_loader
        self.__views = region["views"]
        self.__observed = {}
        self.__shape = tuple(region["crop_yxhw"][-2:])
        self.cost = 0.0
        self.budget = float(budget)
        self.requested = []
        if np.isnan(self.budget) or self.budget < 0:
            raise ValueError("Budget must be nonnegative and not NaN")
        if len(self.__shape) != 2 or any(
            not isinstance(x, int) or x <= 0 for x in self.__shape
        ):
            raise ValueError("Invalid crop dimensions")
        if any(
            not np.isfinite(float(d["dwell_s"])) or float(d["dwell_s"]) <= 0
            for d in self.__views.values()
        ):
            raise ValueError("Dwell must be finite and positive")
        self.available = MappingProxyType(
            {v: float(d["dwell_s"]) for v, d in self.__views.items()}
        )

    def request(self, view):
        if view not in self.__views:
            raise ValueError("Unknown view")
        if view in self.__observed:
            return self.__observed[view]
        dwell = float(self.__views[view]["dwell_s"])
        charge = dwell * 1e6 * np.prod(self.__shape)
        if self.cost + charge > self.budget + 1e-8:
            raise ValueError("Acquisition budget exceeded")
        image = np.asarray(self.__loader(self.__roi, view))
        if image.shape != self.__shape:
            raise ValueError("Image shape differs from cost metadata")
        image = image.copy()
        image.setflags(write=False)
        self.cost += charge
        self.requested.append(view)
        observation = Observation(image, view, dwell, self.cost)
        self.__observed[view] = observation
        return observation


