import numpy as np
from numpy.typing import NDArray
import pytest
import matplotlib.pyplot as plt

from neighpy import NAAppraiser


def objective(x: NDArray) -> float:
    return np.exp(-np.sum(x))


@pytest.fixture
def NAA():
    lower = [-1.0, 0.0]
    upper = (1.0, 10)
    initial_ensemble = np.meshgrid(  # regular grid
        np.sort(np.random.uniform(lower[0], upper[0], 5)),
        np.sort(np.random.uniform(lower[1], upper[1], 5)),
    )  # sorting needed to calculate true intersections in test__axis_intersections
    initial_ensemble = np.array(
        [
            [x, y]
            for x, y in zip(
                initial_ensemble[0].flatten(), initial_ensemble[1].flatten()
            )
        ]
    )
    objectives = np.apply_along_axis(objective, 1, initial_ensemble)
    bounds = ((lower[0], upper[0]), (lower[1], upper[1]))
    n_resample = 10
    n_walkers = 1
    return NAAppraiser(
        n_resample=n_resample,
        n_walkers=n_walkers,
        initial_ensemble=initial_ensemble,
        log_ppd=np.log(objectives),
        bounds=bounds,
        verbose=False,
    )


def test__axis_intersections(NAA):
    # the axis intersections with cell boundaries should be
    # halfway between the cell centres
    _plot = False

    # Choose a random cell from the ensemble
    k = np.random.randint(0, NAA.Ne)
    vk = NAA.initial_ensemble[k]

    # Determine 2D indices of cell
    i, j = np.unravel_index(k, (5, 5))

    axis = 0  # hoizontal axis
    h_intersections, _ = NAA._axis_intersections(axis, vk)
    vk_row = NAA.initial_ensemble.reshape(5, 5, 2)[i, :, axis]
    true_h_intersections = vk_row[:-1] + (vk_row[1:] - vk_row[:-1]) / 2
    assert np.sort(h_intersections) == pytest.approx(true_h_intersections)

    axis = 1  # vertical axis
    v_intersections, _ = NAA._axis_intersections(axis, vk)
    vk_col = NAA.initial_ensemble.reshape(5, 5, 2)[:, j, axis]
    true_v_intersections = vk_col[:-1] + (vk_col[1:] - vk_col[:-1]) / 2
    assert np.sort(v_intersections) == pytest.approx(true_v_intersections)

    if _plot:
        plt.scatter(*NAA.initial_ensemble.T)
        plt.scatter(*vk, c="r")
        for l in true_h_intersections:
            plt.axvline(l, c="g")
        for l in h_intersections:
            plt.axvline(l, c="b", ls=(0, (3, 10, 1, 10)))
        for l in true_v_intersections:
            plt.axhline(l, c="g")
        for l in v_intersections:
            plt.axhline(l, c="b", ls=(0, (3, 10, 1, 10)))

    plt.show()


def test__axis_intersections_cells(NAA):
    # the axis intersections with cell boundaries should be
    # halfway between the cell centres
    _plot = False

    # Choose a random cell from the ensemble
    k = np.random.randint(0, NAA.Ne)
    vk = NAA.initial_ensemble[k]

    # Determine 2D indices of cell
    i, j = np.unravel_index(k, (5, 5))

    axis = 0  # hoizontal axis
    _, h_cells = NAA._axis_intersections(axis, vk)
    true_h_cells = np.arange(i * 5, (i + 1) * 5)
    assert np.sort(h_cells) == pytest.approx(true_h_cells)

    axis = 1  # vertical axis
    _, v_cells = NAA._axis_intersections(axis, vk)
    true_v_cells = np.arange(j, 25, 5)
    assert np.sort(v_cells) == pytest.approx(true_v_cells)

    if _plot:
        plt.scatter(*NAA.initial_ensemble.T)
        plt.scatter(*NAA.initial_ensemble[true_h_cells].T, c="g", marker="x")
        plt.scatter(*NAA.initial_ensemble[h_cells].T, c="b")
        plt.scatter(*NAA.initial_ensemble[true_v_cells].T, c="g", marker="x")
        plt.scatter(*NAA.initial_ensemble[v_cells].T, c="b")
        plt.scatter(*vk, c="r")

    plt.show()


@pytest.mark.parametrize("true_cell", [0, 1, 2, 3, 4])
def test__identify_cell(NAA, true_cell):
    intersections = np.sort(np.random.uniform(size=4))
    cells = np.arange(5)

    # cell bounds
    cell_low = intersections[true_cell - 1] if true_cell != 0 else 0
    cell_high = intersections[true_cell] if true_cell != 4 else 1

    # random point in cell
    xp = np.random.uniform(cell_low, cell_high)

    # identify cell
    cell = NAA._identify_cell(xp, intersections, cells)

    assert cell == true_cell


def test_run(NAA):
    NAA.run()
    assert NAA.mean.shape == (2,)
    assert NAA.sample_mean_error.shape == (2,)
    assert NAA.covariance.shape == (2, 2)
    assert NAA.sample_covariance_error.shape == (2, 2)


def test_MC_integrals(NAA):
    NAA.run(save=True)
    mean = np.mean(NAA.samples, axis=0)
    covariance = np.cov(NAA.samples, rowvar=False, bias=True)

    assert NAA.mean == pytest.approx(mean)
    assert NAA.covariance == pytest.approx(covariance)
    assert NAA.samples.shape == (NAA.nr * NAA.j, 2)


def test_seed():
    initial_ensemble = np.random.rand(15999, 2)
    log_ppd = np.random.rand(15999)

    NAA1 = NAAppraiser(
        n_resample=10,
        n_walkers=2,
        initial_ensemble=initial_ensemble,
        log_ppd=log_ppd,
        bounds=((0, 1), (0, 1)),
        verbose=False,
        seed=42,
    )
    NAA2 = NAAppraiser(
        n_resample=10,
        n_walkers=2,
        initial_ensemble=initial_ensemble,
        log_ppd=log_ppd,
        bounds=((0, 1), (0, 1)),
        verbose=False,
        seed=42,
    )

    NAA1.run()
    NAA2.run()

    assert np.array_equal(NAA1.samples, NAA2.samples)


# ---------------------------------------------------------------------------
# helpers for the tests below
# ---------------------------------------------------------------------------
def _gaussian_problem(ne=2000, seed=0):
    # chi-square misfit of a Gaussian posterior N(mu, sigma^2) per parameter
    rng = np.random.default_rng(seed)
    mu, sigma = np.array([0.3, 5.0]), np.array([0.1, 1.0])
    bounds = ((-1.0, 1.0), (0.0, 10.0))
    ensemble = rng.uniform([-1.0, 0.0], [1.0, 10.0], (ne, 2))
    chi2 = np.sum(((ensemble - mu) / sigma) ** 2, axis=1)
    return ensemble, chi2, bounds, mu, sigma


def _searcher_with_ensemble(ensemble, objectives, bounds, n_unevaluated=0):
    from neighpy import NASearcher

    ne = len(ensemble)
    NAS = NASearcher(lambda x: 0.0, 1, 1, ne + n_unevaluated, 0, bounds)
    NAS.samples[:ne] = ensemble
    NAS.objectives[:ne] = objectives
    NAS.np = ne
    return NAS


# ---------------------------------------------------------------------------
# A: log_ppd_scale
# ---------------------------------------------------------------------------
def test_log_ppd_scale_from_searcher():
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=50)
    NAS = _searcher_with_ensemble(ensemble, chi2, bounds, n_unevaluated=10)

    NAA = NAAppraiser(10, searcher=NAS, log_ppd_scale=-0.5, verbose=False)
    assert NAA.log_ppd == pytest.approx(-0.5 * chi2)
    # unevaluated models (objective = inf) must not enter the ensemble
    assert NAA.Ne == 50
    assert np.all(np.isfinite(NAA.log_ppd))

    NAA_default = NAAppraiser(10, searcher=NAS, verbose=False)
    assert NAA_default.log_ppd == pytest.approx(-chi2)


def test_log_ppd_scale_recovers_gaussian_posterior():
    # with log_ppd = -0.5 * chi2 the posterior std must match the true one;
    # with log_ppd = -chi2 it is too small by a factor sqrt(2)
    ensemble, chi2, bounds, mu, sigma = _gaussian_problem()
    NAS = _searcher_with_ensemble(ensemble, chi2, bounds)
    stds = {}
    for scale in (-0.5, -1.0):
        NAA = NAAppraiser(
            5000, searcher=NAS, log_ppd_scale=scale, verbose=False, seed=1
        )
        NAA.run(save=False)
        assert NAA.mean == pytest.approx(mu, rel=0.05, abs=0.02)
        stds[scale] = np.sqrt(np.diag(NAA.covariance))
    assert stds[-0.5] == pytest.approx(sigma, rel=0.1)
    assert stds[-1.0] == pytest.approx(sigma / np.sqrt(2), rel=0.1)


# ---------------------------------------------------------------------------
# B: burn-in
# ---------------------------------------------------------------------------
def test_burn_in_discards_first_steps():
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=200)
    kwargs = dict(
        initial_ensemble=ensemble, log_ppd=-0.5 * chi2, bounds=bounds, verbose=False
    )
    n, burn = 30, 20
    NAA_burn = NAAppraiser(n, burn_in=burn, seed=3, **kwargs)
    NAA_full = NAAppraiser(n + burn, burn_in=0, seed=3, **kwargs)
    NAA_burn.run()
    NAA_full.run()
    assert NAA_burn.samples.shape == (n, 2)
    # same chain, with the first `burn` steps dropped
    assert np.array_equal(NAA_burn.samples, NAA_full.samples[burn:])


# ---------------------------------------------------------------------------
# C: walker start points
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("start", ["random", "ranked"])
def test_start_points(start):
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=200)
    log_ppd = -0.5 * chi2
    NAA = NAAppraiser(
        20, n_walkers=5, initial_ensemble=ensemble, log_ppd=log_ppd,
        bounds=bounds, verbose=False, seed=0,
    )
    start_points = NAA._choose_start_points(start, start_fraction=0.2)
    assert len(set(start_points.tolist())) == 5  # no duplicates
    assert start_points[0] == np.argmax(log_ppd)
    if start == "ranked":
        assert start_points.tolist() == np.argsort(-log_ppd)[:5].tolist()
    else:
        threshold = np.sort(log_ppd)[-int(0.2 * 200)]
        assert np.all(log_ppd[start_points] >= threshold)


@pytest.mark.parametrize("start", ["random", "ranked"])
def test_seed_multiple_walkers(start):
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=200)
    results = []
    for _ in range(2):
        NAA = NAAppraiser(
            20, n_walkers=4, initial_ensemble=ensemble, log_ppd=-0.5 * chi2,
            bounds=bounds, verbose=False, seed=7,
        )
        NAA.run(start=start)
        results.append(NAA.samples)
    assert np.array_equal(results[0], results[1])


# ---------------------------------------------------------------------------
# D: intersections restricted to the bounds, rejection cap
# ---------------------------------------------------------------------------
def test_axis_intersections_within_bounds():
    rng = np.random.default_rng(0)
    bounds = ((0.0, 1.0),) * 4
    ensemble = rng.uniform(0, 1, (300, 4))
    log_ppd = -100 * np.sum((ensemble - 0.95) ** 2, axis=1)
    NAA = NAAppraiser(
        10, initial_ensemble=ensemble, log_ppd=log_ppd, bounds=bounds, verbose=False
    )
    for _ in range(200):
        x = rng.uniform(0, 1, 4)
        axis = rng.integers(4)
        intersections, cells = NAA._axis_intersections(axis, x)
        assert len(cells) == len(intersections) + 1
        assert np.all(intersections > 0) and np.all(intersections < 1)
        assert np.all(np.diff(intersections) > 0)
        # every cell returned must be the nearest cell somewhere in the bounds
        edges = np.concatenate(([0.0], intersections, [1.0]))
        for c, lo, hi in zip(cells, edges[:-1], edges[1:]):
            y = x.copy()
            y[axis] = 0.5 * (lo + hi)
            assert np.argmin(np.sum(NAA.Cm * (y - ensemble) ** 2, axis=1)) == c


def test_rejection_cap():
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=200)
    NAA = NAAppraiser(
        50, initial_ensemble=ensemble, log_ppd=-50 * chi2, bounds=bounds,
        verbose=False, seed=0, max_rejections=1,
    )
    with pytest.warns(UserWarning, match="max_rejections"):
        NAA.run()
    assert NAA.n_rejection_failures > 0
    assert np.all(NAA.samples >= NAA.lower) and np.all(NAA.samples <= NAA.upper)


# ---------------------------------------------------------------------------
# E: input validation and sample counts
# ---------------------------------------------------------------------------
def test_n_resample_not_divisible_by_n_walkers():
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=200)
    NAA = NAAppraiser(
        10, n_walkers=3, initial_ensemble=ensemble, log_ppd=-0.5 * chi2,
        bounds=bounds, verbose=False, seed=0,
    )
    NAA.run()
    assert NAA.samples.shape == (10, 2)


def test_invalid_inputs():
    ensemble, chi2, bounds, _, _ = _gaussian_problem(ne=20)
    kwargs = dict(
        initial_ensemble=ensemble, log_ppd=-0.5 * chi2, bounds=bounds, verbose=False
    )
    with pytest.raises(ValueError):
        NAAppraiser(10, n_walkers=0, **kwargs)
    with pytest.raises(ValueError):
        NAAppraiser(10, burn_in=-1, **kwargs)

    NAA = NAAppraiser(10, n_walkers=5, **kwargs)
    with pytest.raises(ValueError):
        NAA.run(start_fraction=0.0)  # previously selected *all* cells
    with pytest.raises(ValueError):
        NAA.run(start_fraction=0.1)  # 2 candidates for 5 walkers
    with pytest.raises(ValueError):
        NAA.run(start="unknown")
