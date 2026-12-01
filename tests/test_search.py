import numpy as np
from numpy.typing import NDArray
import pytest
from scipy.spatial import Voronoi
from shapely.geometry import LineString, Point
from shapely.ops import polygonize
import matplotlib.pyplot as plt

from neighpy import NASearcher


def objective(x: NDArray) -> float:
    return -np.sum(x)


@pytest.fixture
def NAS():
    ns = 10
    nr = 5
    ni = 5
    n = 20
    bounds = ((-1.0, 1.0), (0.0, 10.0))
    seed = 42
    return NASearcher(objective, ns, nr, ni, n, bounds, seed=seed)


def test__initial_random_search(NAS):
    new_samples = NAS._initial_random_search()
    assert new_samples.shape == (NAS.ni, len(NAS.bounds))

    NAS._update_ensemble(new_samples)
    assert not np.array_equal(
        NAS.samples[: NAS.ni], np.zeros((NAS.ni, len(NAS.bounds)))
    )
    assert not np.array_equal(NAS.objectives[: NAS.ni], np.zeros(NAS.ni))

    assert np.array_equal(
        NAS.samples[NAS.ni :], np.zeros((NAS.nt - NAS.ni, len(NAS.bounds)))
    )
    assert np.array_equal(NAS.objectives[NAS.ni :], np.full(NAS.nt - NAS.ni, np.inf))


def test__get_best_indices(NAS):
    new_samples = NAS._initial_random_search()
    NAS._update_ensemble(new_samples)

    inds = NAS._get_best_indices()

    assert len(inds) == NAS.nr
    assert np.all(inds < NAS.ni)  # all indices should be from initial random search
    assert not np.array_equal(
        NAS.samples[inds], np.zeros((NAS.nr, len(NAS.bounds)))
    )  # all samples should be non-zero
    assert not np.array_equal(
        NAS.objectives[inds], np.zeros(NAS.nr)
    )  # all objectives should be non-zero


@pytest.mark.flaky(reruns=5, only_rerun="assert")
def test_random_walk_in_voronoi(NAS):
    _plot = False

    old_samples = np.meshgrid(
        np.random.uniform(NAS.lower[0], NAS.upper[0], 5),
        np.random.uniform(NAS.lower[1], NAS.upper[1], 5),
    )
    points = np.array(
        [[x, y] for x, y in zip(old_samples[0].flatten(), old_samples[1].flatten())]
    )
    points += np.random.randn(*points.shape) * 0.05
    for axis in range(NAS.nd):
        points[:, axis] = np.clip(points[:, axis], NAS.lower[axis], NAS.upper[axis])
    NAS._update_ensemble(points)

    # NA measures distances in the Cm-scaled metric, i.e. Euclidean distance in
    # coordinates scaled by 1/(upper - lower). Build the Voronoi diagram there.
    scale = np.sqrt(NAS.Cm)
    vor = Voronoi(points * scale)
    lines = [
        LineString(vor.vertices[line]) for line in vor.ridge_vertices if -1 not in line
    ]

    polys = list(polygonize(lines))

    for k, vk in enumerate(points):
        # find if point has a polygon
        for poly in polys:
            if poly.contains(Point(vk * scale)):
                # perform random walk
                new_samples = NAS._random_walk_in_voronoi(
                    vk, k, np.random.default_rng(42)
                )
                assert new_samples.shape == (NAS.nspnr, NAS.nd)
                if _plot:
                    plt.plot(
                        *(new_samples * scale).T, "o-", color="blue"
                    )
                for sample in new_samples:
                    assert poly.contains(Point(sample * scale))

    if _plot:
        for poly in polys:
            plt.plot(*poly.exterior.xy, color="black")
        plt.scatter(*points.T, color="red")
        plt.axvline(NAS.lower[0], color="black", ls="--")
        plt.axvline(NAS.upper[0], color="black", ls="--")
        plt.axhline(NAS.lower[1], color="black", ls="--")
        plt.axhline(NAS.upper[1], color="black", ls="--")

        eps = 0.05 * np.sqrt(1 / NAS.Cm)
        plt.xlim(NAS.lower[0] - eps[0], NAS.upper[0] + eps[0])
        plt.ylim(NAS.lower[1] - eps[1], NAS.upper[1] + eps[1])
        plt.show()


def test_run(NAS):
    NAS.run()
    assert np.all(NAS.objectives != np.inf)
    assert np.all(NAS.samples != 0)
    assert np.all(NAS.samples != np.inf)
    assert np.all(NAS.samples != -np.inf)
    assert np.all(NAS.samples != np.nan)
    assert np.all(NAS.samples != -np.nan)
    assert np.all(NAS.samples >= NAS.lower)
    assert np.all(NAS.samples <= NAS.upper)
    assert NAS.np == NAS.nt


def test_objective_args():
    def objective(x: NDArray, a: int, b: float) -> float:
        return (-np.sum(x) * a) / b

    a = 2
    b = 3.0
    args = (a, b)
    NAS = NASearcher(objective, 10, 5, 5, 20, ((-1.0, 1.0), (0.0, 10.0)), args=args)

    x = np.array([1, 2, 3])
    assert NAS.objective(x) == -4.0


def test_seed():
    NAS1 = NASearcher(objective, 10, 5, 5, 20, ((-1.0, 1.0), (0.0, 10.0)), seed=42)
    NAS2 = NASearcher(objective, 10, 5, 5, 20, ((-1.0, 1.0), (0.0, 10.0)), seed=42)

    NAS1.run()
    NAS2.run()

    assert np.all(NAS1.samples == NAS2.samples)
    assert np.all(NAS1.objectives == NAS2.objectives)


def _nearest(x: NDArray, ensemble: NDArray, Cm: NDArray) -> int:
    # nearest model in the Cm-scaled metric used by the Neighbourhood Algorithm
    return int(np.argmin(np.sum(Cm * (x - ensemble) ** 2, axis=1)))


@pytest.mark.parametrize(
    "bounds",
    [
        ((0.0, 1.0),) * 4,  # unit bounds (Cm = 1)
        ((-1.0, 1.0), (0.0, 10.0), (5.0, 6.0), (-100.0, 100.0)),  # Cm != 1
    ],
)
def test_random_walk_stays_in_voronoi_cell(bounds):
    # every sample of the walk (not just the first) must stay in cell k,
    # in more than 2 dimensions and with unequal parameter ranges
    NAS = NASearcher(objective, 10, 1, 50, 1, bounds, seed=0)
    NAS._update_ensemble(NAS._initial_random_search())
    ensemble = NAS.samples[: NAS.np]
    rng = np.random.default_rng(1)
    for k in range(0, NAS.np, 5):
        new_samples = NAS._random_walk_in_voronoi(ensemble[k].copy(), k, rng, 200)
        assert new_samples.shape == (200, NAS.nd)
        for sample in new_samples:
            assert _nearest(sample, ensemble, NAS.Cm) == k
            assert np.all(sample >= NAS.lower) and np.all(sample <= NAS.upper)


def test_random_walk_is_uniform_in_voronoi_cell():
    # the walk should sample the Voronoi cell uniformly; compare against exact
    # uniform samples of the cell obtained by rejection
    from scipy.stats import ks_2samp

    bounds = ((-1.0, 1.0), (0.0, 10.0), (5.0, 6.0))
    NAS = NASearcher(objective, 10, 1, 30, 1, bounds, seed=3)
    NAS._update_ensemble(NAS._initial_random_search())
    ensemble = NAS.samples[: NAS.np]
    k = 7

    walk = NAS._random_walk_in_voronoi(
        ensemble[k].copy(), k, np.random.default_rng(0), 10000
    )

    rng = np.random.default_rng(1)
    mc = rng.uniform(NAS.lower, NAS.upper, size=(1_000_000, NAS.nd))
    d2 = np.stack([np.sum(NAS.Cm * (mc - e) ** 2, axis=1) for e in ensemble])
    reference = mc[np.argmin(d2, axis=0) == k]

    for i in range(NAS.nd):
        # thin the walk to reduce autocorrelation between successive samples
        assert ks_2samp(walk[::20, i], reference[:, i]).pvalue > 0.01


def test_samples_per_cell():
    # ns % nr best cells get one extra sample, as in Sambridge's NA_sample
    NAS = NASearcher(objective, 10, 3, 5, 2, ((-1.0, 1.0), (0.0, 10.0)))
    assert NAS._samples_per_cell.tolist() == [4, 3, 3]
    assert NAS._samples_per_cell.sum() == NAS.ns


@pytest.mark.parametrize("ns, nr", [(10, 3), (7, 5), (3, 5)])
def test_run_ns_not_divisible_by_nr(ns, nr):
    NAS = NASearcher(objective, ns, nr, 5, 4, ((-1.0, 1.0), (0.0, 10.0)), seed=0)
    NAS.run(parallel=False)
    assert NAS.np == NAS.nt
    assert np.all(np.isfinite(NAS.objectives))
    assert np.all(NAS.samples >= NAS.lower)
    assert np.all(NAS.samples <= NAS.upper)


def test_parallel_matches_serial():
    # same seed must give identical results in parallel and serial mode;
    # previously the generators were not advanced in parallel mode, so every
    # iteration reused the same random numbers
    args = (objective, 10, 5, 5, 6, ((-1.0, 1.0), (0.0, 10.0)))
    NAS_par = NASearcher(*args, seed=42)
    NAS_ser = NASearcher(*args, seed=42)
    NAS_par.run(parallel=True)
    NAS_ser.run(parallel=False)
    assert np.array_equal(NAS_par.samples, NAS_ser.samples)


def test_get_best_indices_breaks_ties_randomly():
    NAS = NASearcher(objective, 10, 3, 20, 1, ((-1.0, 1.0), (0.0, 10.0)), seed=0)
    NAS._update_ensemble(NAS._initial_random_search())
    NAS.objectives[: NAS.np] = 1.0  # all models equally good
    picks = {tuple(sorted(NAS._get_best_indices())) for _ in range(20)}
    assert len(picks) > 1  # not always the same (lowest) indices
    for p in picks:
        assert all(i < NAS.np for i in p)  # never an unevaluated model
