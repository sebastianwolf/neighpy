from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from typing import Tuple
import warnings
from joblib import Parallel, delayed
from tqdm import tqdm
from os import cpu_count

from ._mcintegrals import MCIntegrals
from .search import NASearcher


class NAAppraiser:
    r"""
    Can be initialized with either a :code:`NASearcher` object or the :code:`initial_ensemble`, :code:`log_ppd` and :code:`bounds`.
    If initialising with a :code:`NASearcher` object, the log posterior probability density is computed from the
    :code:`NASearcher.objectives` as :code:`log_ppd = log_ppd_scale * NASearcher.objectives`.

    For example, if the objective function used in the :code:`NASearcher` is the chi-square data misfit

    .. math:: \Phi(\mathbf{m}) = (\mathbf{d} - \mathbf{G}(\mathbf{m}))^TC_d^{-1}(\mathbf{d} - \mathbf{G}(\mathbf{m}))

    then the Gaussian negative log-likelihood is :math:`\frac{1}{2}\Phi(\mathbf{m})`, so
    :code:`log_ppd_scale=-0.5` should be used (as in Sambridge's NA-Bayes code).
    The default :code:`log_ppd_scale=-1` assumes the objective already is the negative log posterior.
    Note that the factor matters: using :math:`-\Phi` instead of :math:`-\frac{1}{2}\Phi` squares the
    posterior, halving all variances.

    Args:
        n_resample (int): The total number of samples to generate in the appraisal (excluding burn-in).
            Distributed as evenly as possible over the walkers.
        n_walkers (int): The number of walkers to use in parallel.
        searcher (NASearcher): The searcher object used to generate the initial ensemble and log_ppd. If this is not None, the :code:`initial_ensemble`, :code:`log_ppd` and :code:`bounds` will be taken from this object.
        initial_ensemble (NDArray): The initial ensemble of samples.  Ignored if :code:`searcher` is not None.
        log_ppd (NDArray): The log posterior probability values for each sample. Ignored if :code:`searcher` is not None.
        bounds (Tuple[Tuple[float, float], ...]): The bounds of the parameter space. Ignored if :code:`searcher` is not None.
        verbose (bool): Whether to display a progress bar.
        seed (int): Seed for the random number generator.
        log_ppd_scale (float): Factor converting :code:`searcher.objectives` into the log posterior,
            :code:`log_ppd = log_ppd_scale * objectives`. Only used if :code:`searcher` is given.
            Use -0.5 if the objective is a chi-square misfit.
        burn_in (int): Number of steps of each walker that are discarded before samples are collected.
            Sambridge's NA-Bayes code discards as many steps as it keeps.
        max_rejections (int): Maximum number of rejected proposals in a single Gibbs step.
            If exceeded, the walker keeps its current position along that axis and the failure is counted
            in :code:`n_rejection_failures` (as in Sambridge's NA-Bayes code).
    """

    def __init__(
        self,
        n_resample: int,
        n_walkers: int = 1,
        searcher: NASearcher | None = None,
        initial_ensemble: NDArray | None = None,
        log_ppd: NDArray | None = None,
        bounds: Tuple[Tuple[float, float], ...] | None = None,
        verbose: bool = True,
        seed: int | None = None,
        log_ppd_scale: float = -1.0,
        burn_in: int = 0,
        max_rejections: int = 2000,
    ):
        if n_walkers < 1:
            raise ValueError(f"n_walkers must be at least 1, got {n_walkers}")
        if n_resample < 1:
            raise ValueError(f"n_resample must be at least 1, got {n_resample}")
        if burn_in < 0:
            raise ValueError(f"burn_in must be non-negative, got {burn_in}")
        if max_rejections < 1:
            raise ValueError(f"max_rejections must be at least 1, got {max_rejections}")

        if isinstance(searcher, NASearcher):
            # only use models that have actually been evaluated
            initial_ensemble = searcher.samples[: searcher.np]
            log_ppd = log_ppd_scale * searcher.objectives[: searcher.np]
            bounds = searcher.bounds

        self.initial_ensemble = initial_ensemble
        self.log_ppd = log_ppd
        self.bounds = bounds
        self.nd = len(bounds)
        self.lower = np.array([b[0] for b in bounds])
        self.upper = np.array([b[1] for b in bounds])
        self.Cm = 1 / (self.upper - self.lower) ** 2
        self.verbose = verbose
        self.burn_in = burn_in
        self.max_rejections = max_rejections

        self.Ne = len(initial_ensemble)
        self.j = n_walkers
        self.nr = n_resample // n_walkers
        # distribute the remainder so that exactly n_resample samples are generated
        self._samples_per_walker = [
            self.nr + (i < n_resample % n_walkers) for i in range(n_walkers)
        ]
        self.n_rejection_failures = 0

        ss = np.random.SeedSequence(seed)
        self.rngs = [np.random.default_rng(s) for s in ss.spawn(self.j)]
        # separate stream for choosing walker start points
        self._rng_start = np.random.default_rng(ss.spawn(1)[0])

    def run(
        self, save: bool = True, start_fraction: float = 0.5, start: str = "random"
    ) -> None:
        """
        Perform the appraisal stage of the Neighbourhood Algorithm.
        Calculates a few basic MC integrals (mean, covariance and their errors).

        Args:
            save: bool - whether to save the new samples from the appraisal.  Set to :code:False to save memory, or if you only want a mean and covariance.
            start_fraction: float - the fraction of the best cells to start the random walks from.  This is used to avoid walking in low probability regions.  Only used if :code:`n_walkers > 1` and :code:`start="random"`.
            start: str - how to choose the starting cells of the walkers if :code:`n_walkers > 1`.
                :code:`"random"`: the first walker starts in the best cell, the others in randomly chosen cells
                among the best :code:`start_fraction` of the ensemble.
                :code:`"ranked"`: walker i starts in the i-th best cell (as in Sambridge's NA-Bayes code).
                With a single walker, the walk always starts in the best cell.

        Populates the following attributes:

        - **samples** (`NDArray`) - the samples generated by the appraisal (if :code:`save=True`).
        - **mean** (`NDArray`) - the mean of the samples.
        - **sample_mean_error** (`NDArray`) - the error in the mean.
        - **covariance** (`NDArray`) - the covariance of the samples.
        - **sample_covariance_error** (`NDArray`) - the error in the covariance.
        - **n_rejection_failures** (`int`) - number of Gibbs steps in which :code:`max_rejections` was exceeded.
        """
        if self.j == 1:
            accumulator, n_failed = self._run_serial(save)
        else:
            start_points = self._choose_start_points(start, start_fraction)
            accumulator, n_failed = self._run_parallel(save, start_points)

        self.n_rejection_failures = n_failed
        if n_failed > 0:
            warnings.warn(
                f"{n_failed} Gibbs steps exceeded max_rejections={self.max_rejections}; "
                "the walker stayed at its current position in these steps. "
                "Consider checking the scaling of log_ppd."
            )

        self.mean = accumulator.mean()
        self.sample_mean_error = accumulator.sample_mean_error()
        self.covariance = accumulator.covariance()
        self.sample_covariance_error = accumulator.sample_covariance_error()
        if save and accumulator.samples is not None:
            self.samples = np.stack(accumulator.samples)

    def _choose_start_points(self, start: str, start_fraction: float) -> NDArray:
        best = np.argmax(self.log_ppd)
        if start == "ranked":
            if self.j > self.Ne:
                raise ValueError(
                    f"n_walkers={self.j} is larger than the ensemble size {self.Ne}"
                )
            return np.argsort(-self.log_ppd, kind="stable")[: self.j]

        if start != "random":
            raise ValueError(f"start must be 'random' or 'ranked', got {start!r}")
        if start_fraction < 0 or start_fraction > 1:
            raise ValueError("start_fraction must be between 0 and 1")

        # select start points among the best start_fraction*100% of cells
        # to avoid walking in low probability regions
        n_candidates = int(self.Ne * start_fraction)
        if n_candidates < self.j:
            raise ValueError(
                f"start_fraction={start_fraction} gives {n_candidates} candidate start "
                f"cells, fewer than n_walkers={self.j}. Increase start_fraction."
            )
        candidates = np.argpartition(self.log_ppd, -n_candidates)[-n_candidates:]
        start_points = self._rng_start.choice(candidates, self.j, replace=False)
        # ensure that the first walker starts at the best cell, without duplicates
        if best in start_points:
            start_points[start_points == best] = start_points[0]
        start_points[0] = best
        return start_points

    def _run_serial(self, save: bool = True) -> Tuple[MCIntegrals, int]:
        start = np.argmax(self.log_ppd)
        accumulator = MCIntegrals(self.nd, save)
        return self._appraise(
            accumulator, self.rngs[0], start, self._samples_per_walker[0]
        )

    def _run_parallel(
        self, save: bool, start_points: NDArray
    ) -> Tuple[MCIntegrals, int]:
        n_jobs = min(self.j, cpu_count())
        with Parallel(n_jobs=n_jobs) as parallel:
            # create a MCIntegrals object for each walker
            accumulators = [MCIntegrals(self.nd, save) for _ in range(self.j)]

            # run the walkers in parallel
            results = parallel(
                delayed(self._appraise)(acc, rng, start, n)
                for acc, rng, start, n in zip(
                    accumulators, self.rngs, start_points, self._samples_per_walker
                )
            )

        # combine the results
        accumulator = MCIntegrals(self.nd, save)
        n_failed = 0
        for acc, failed in results:
            accumulator.accumulate(acc)
            n_failed += failed

        return accumulator, n_failed

    def _appraise(
        self,
        accumulator: MCIntegrals,
        rng: np.random.Generator,
        start_k: int = 0,
        n_samples: int | None = None,
    ) -> Tuple[MCIntegrals, int]:
        stats = {"failed": 0}
        for x in self._random_walk_through_parameter_space(
            rng, start_k, n_samples, stats
        ):
            accumulator.accumulate(x)
        return accumulator, stats["failed"]

    def _random_walk_through_parameter_space(
        self,
        rng: np.random.Generator,
        start_k: int = 0,
        n_samples: int | None = None,
        stats: dict | None = None,
    ):
        """
        Perform the random walk through parameter space.
        The first :code:`burn_in` steps are discarded, then a new sample is
        yielded at each step to be used for calculating summary statistics.
        """
        if n_samples is None:
            n_samples = self.nr
        if stats is None:
            stats = {"failed": 0}
        xA = self.initial_ensemble[start_k].copy()
        for step in tqdm(
            range(self.burn_in + n_samples),
            desc="NAII - Random Walk",
            disable=not self.verbose,
        ):
            for i in range(self.nd):
                intersections, cells = self._axis_intersections(i, xA)
                xpi = self._random_step(i, intersections, cells, rng)
                if xpi is None:
                    # too many rejections: stay at the current position
                    stats["failed"] += 1
                else:
                    xA[i] = xpi
            if step >= self.burn_in:
                yield xA

    def _axis_intersections(self, axis: int, xA: NDArray) -> Tuple[NDArray, NDArray]:
        """
        Calculate the intersections of an axis passing through point vk in the kth cell
        with the boundaries of all cells, within the bounds of the parameter space.

        Returns the intersection points and the cells the axis passes through
        """

        # The perpendicular distance to the axis from the current point in the walk
        # is constant as we traverse along the axis, so calculate before recursion
        d = (
            xA - self.initial_ensemble
        ) ** 2  # component-wise squared distance to all other cells
        d2 = np.sum(d * self.Cm, axis=1)  # total scaled distance to all other cells
        k = np.argmin(d2)  # index of the nearest cell
        dk2 = np.sum(
            np.delete(d, axis, 1) * np.delete(self.Cm, axis), axis=1
        )  # perpendicular distance to axis

        # Travel down the axis
        down_intersections, down_cells = self._get_axis_intersections(
            axis, k, dk2, down=True
        )
        # reverse the order of the down intersections and cells
        # so that the order of the intersections is from lowest to highest
        down_intersections = down_intersections[::-1]
        down_cells = down_cells[::-1]

        # Travel up the axis
        up_intersections, up_cells = self._get_axis_intersections(axis, k, dk2, up=True)

        return np.array(down_intersections + up_intersections), np.array(
            down_cells + [k] + up_cells
        )

    def _random_step(self, axis, intersections, cells, rng):
        """
        Draw a new position along the axis from the neighbourhood approximation of
        the conditional PPD, by rejection sampling (eqn (24) Sambridge 1999(II)).
        intersections are the points where the axis intersects the boundaries of the
        cells within the parameter bounds.

        Returns None if no proposal was accepted within max_rejections attempts.
        """
        # all cells in `cells` overlap the parameter bounds, so this is the
        # maximum of the conditional PPD along the axis
        logPmax = np.max(self.log_ppd[cells])
        for _ in range(self.max_rejections):
            xpi = rng.uniform(self.lower[axis], self.upper[axis])  # proposed step
            k = self._identify_cell(xpi, intersections, cells)  # cell containing xpi

            r = rng.uniform(0, 1)
            logPxpi = self.log_ppd[k]
            if np.log(r) < logPxpi - logPmax:  # eqn (24) Sambridge 1999(II)
                return xpi
        return None

    def _get_axis_intersections(
        self, axis: int, k: int, di2: NDArray, down: bool = False, up: bool = False
    ):
        """
        axis: int - the axis to travel along
        k: int - the index of the current cell
        di2: NDArray - the perpendicular distance to the axis from current point in walk
        down: bool - whether to travel down the axis
        up: bool - whether to travel up the axis

        Returns:
            intersections: NDArray - the intersection points
            cells: NDArray - the cells the axis passes through
        """
        assert not (down and up)

        intersections = []
        cells = []

        # eqn (19) Sambridge 1999
        vk = self.initial_ensemble[k]
        vki = vk[axis]
        vji = self.initial_ensemble[:, axis]
        a = di2[k] - di2
        b = self.Cm[axis] * (vki - vji)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            xji = 0.5 * (vki + vji + a / b)

        if down:
            # isfinite check handles previous divide by zero
            mask = (vki <= vji) | ~np.isfinite(xji)
            closest = np.argmax
        else:
            mask = (vki >= vji) | ~np.isfinite(xji)
            closest = np.argmin

        xji = np.ma.array(xji, mask=mask)
        if xji.count() > 0:  # valid intersections found
            k_new = closest(xji)  # closest to vk
            x_new = float(xji[k_new])

            # Stop once the boundary lies outside the parameter space: the current
            # cell then extends to the bound and cells beyond it are never visited.
            # (as in NNaxis_int in Sambridge's NA-Bayes code)
            if (down and x_new <= self.lower[axis]) or (
                up and x_new >= self.upper[axis]
            ):
                return intersections, cells

            intersections += [x_new]
            cells += [k_new]

            new_intersections, new_cells = self._get_axis_intersections(
                axis, k_new, di2, down, up
            )
            return intersections + new_intersections, cells + new_cells

        return intersections, cells

    def _identify_cell(self, xp: float, intersections: NDArray, cells: NDArray) -> int:
        """
        Given a set of intersections and the cells they pass through,
        identify the cell that contains the point xp.
        """
        if len(intersections) == 0:
            # a single cell spans the whole axis within the bounds
            return cells[0]
        closest_intersection = np.argmin(np.abs(intersections - xp))
        cell_id = (
            closest_intersection
            if xp < intersections[closest_intersection]
            else closest_intersection + 1
        )
        return cells[cell_id]
