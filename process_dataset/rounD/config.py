"""Recording and window conventions for the Neuweiler experiment."""

from tools.dataset_paths import evt_directory, world_directory

RESULTS = world_directory("rounD")
EVT = evt_directory("rounD")
WORK = RESULTS / "execution"

SEED = 20260926
N = 150
HISTORY = 50
STRIDE = 125
K = 6
