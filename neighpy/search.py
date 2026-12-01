import numpy as np
from numpy.typing import NDArray
from typing import Any, Tuple, Protocol, Union
from joblib import Parallel, delayed
from tqdm import tqdm
from os import cpu_count
import os
import shutil

import time
import subprocess
import json
import re


def jobs_running_slurm(job_ids):
    result = subprocess.run(["squeue", "--noheader", "--jobs", ",".join(job_ids)],
                            capture_output=True, text=True)
    return bool(result.stdout.strip())


def jobs_running(job_ids,scheduler):

    if scheduler == "pbs":
        result = subprocess.run(["qstat"], capture_output=True, text=True)
        # qstat output contains job IDs in the first column
        # be careful here, this very much depends on the server that you are running on.
        running_ids = {line.split()[0] for line in result.stdout.strip().splitlines()[2:]}  # skip header
        running_job_numbers = {rid.split('.', 1)[0] for rid in running_ids}
        return any(jid in running_job_numbers for jid in job_ids)
    elif scheduler == "slurm":
        result = subprocess.run(["squeue", "--noheader", "--jobs", ",".join(job_ids)],
            capture_output=True, text=True)
        return bool(result.stdout.strip())
        # result = subprocess.run(["squeue", "--noheader", "-o", "%A"], capture_output=True, text=True)
        # running_ids = set(result.stdout.strip().splitlines())
        # return any(jid in running_ids for jid in job_ids)
    else:
        raise RuntimeError("No valid scheduler provided.")


def read_misfit(filename="misfit.txt"):
    """Read misfit value from file and return as float."""
    with open(filename, "r") as f:
        return float(f.read().strip())

class ObjectiveFunction(Protocol):
    """
    :meta private:
    """

    def __call__(self, x: NDArray, *args: Any) -> float:
        # Any type hint because the objective function supplied by the user can have any signature
        # as long as its first argument is of type NDArray and returns a float
        # A type hint of Callable[[NDArray], float] would be too restrictive
        # A type checker will probably complain about this, but it's the best we can do for now
        # From python 3.10, we can use ParamSpec to define a generic type hint for the objective
        # function, and remove this protocol
        #
        # Example:
        # P = ParamSpec("P")
        # class NASearcher:
        #     def __init__(self, objective: Callable[Concatenate[NDArray, P], float]):
        ...


class NASearcher:
    """
    Args:
        objective (Callable[[NDArray], float]): The objective function to minimize.
            This function should take a single argument of type NDArray and return a float.
        ns (int): The number of samples generated at each iteration.
        nr (int): The number of cells to resample.
        ni (int): The number of samples from initial random search.
        n (int): The number of iterations.
        bounds (Tuple[Tuple[float, float], ...]): A tuple of tuples representing the bounds of the search space.
            Each inner tuple represents the lower and upper bounds for a specific dimension.
        args (Tuple, optional): Additional arguments to pass to the objective function.
        seed (int, optional): Seed for the random number generator.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        ns: int,
        nr: int,
        ni: int,
        n: int,
        bounds: Tuple[Tuple[float, float], ...],
        args: Tuple = (),
        seed: Union[int, None] = None,
    ) -> None:
        self._objective = objective
        self.objective_args = args
        self.scheduler = None

        self.ns = ns  # number of samples generated at each iteration
        self.nr = nr  # number of cells to resample
        self.nspnr = ns // nr  # number of samples per cell to generate
        # As in Sambridge's NA_sample: if ns is not divisible by nr, the
        # ns % nr best cells each get one extra sample, so exactly ns samples
        # are generated per iteration. Index 0 corresponds to the best cell.
        self._samples_per_cell = np.array(
            [self.nspnr + (j < ns % nr) for j in range(nr)], dtype=int
        )
        self.ni = ni  # number of samples from initial random search
        self.n = n  # number of iterations
        self.nt = ni + n * ns  # total number of samples
        self.np = 0  # running total of number of samples

        self.parentdir = os.getcwd()
        self.singlerundir = self.parentdir + '/FwdModels'
        self.bounds = bounds  # bounds of the search space
        self.nd = len(bounds)  # number of dimensions
        self.lower = np.array([b[0] for b in bounds])
        self.upper = np.array([b[1] for b in bounds])
        self.Cm = (
            1 / (self.upper - self.lower) ** 2
        )  # (diagonal) prior covariance matrix

        self.samples = np.zeros((self.nt, self.nd))
        self.objectives = np.full(
            self.nt, np.inf
        )  # start with inf since we want to minimize
        self._current_best_ind = 0

        ss = np.random.SeedSequence(seed)
        self.rngs = [np.random.default_rng(s) for s in ss.spawn(self.nr)]
        # separate stream for randomly breaking ties between equal misfits
        self._rng_order = np.random.default_rng(ss.spawn(1)[0])

    def run(self, parallel=True) -> None:
        """
        Run the Direct Search.

        Populates the following attributes:

        - **samples** (`NDArray`) - samples generated by the direct search.
        - **objectives** (`NDArray`) - objective function values for each sample.

        """
        n_jobs = min(self.nr, cpu_count()) if parallel else 1
        print("cpu_count is",cpu_count())
        with Parallel(n_jobs=n_jobs) as _parallel:
            # initial random search
            print("NAI - Initial Random Search")
            new_samples = self._initial_random_search()
            self._update_ensemble(new_samples, _parallel)

            # main optimisation loop
            for _ in tqdm(range(self.n), desc="NAI - Optimisation Loop"):
                t1 = time.time()
                new_samples = self._resample_best_cells(_parallel)
                t2 = time.time()
                
                self._update_ensemble(new_samples, _parallel)
                t3 = time.time()

                print(f"Execution time random walk: {t2 - t1:.6f} seconds")
                print(f"Execution time update ensamble: {t3 - t2:.6f} seconds")

    def run_external(self, parallel=True, path='.') -> None:
        """
        Run the Direct Search.

        Populates the following attributes:

        - **samples** (`NDArray`) - samples generated by the direct search.
        - **objectives** (`NDArray`) - objective function values for each sample.

        """
        # initial random search
        print("NAI - Initial Random Search")
        new_samples = self._initial_random_search()
        self._update_ensemble_external(path,new_samples)

        n_jobs = min(self.nr, cpu_count()) if parallel else 1
        print("cpu_count is",cpu_count())
        with Parallel(n_jobs=n_jobs) as _parallel: # this loop only parallelises the voronoi parameter search. Not needed in case the objective function takes MOST of the computational time.
            # main optimisation loop
            for _ in range(self.n):
                t1 = time.time()
                new_samples = self._resample_best_cells(_parallel)
                t2 = time.time()
                
                self._update_ensemble_external(path,new_samples)
                t3 = time.time()
                # print("new_samples",new_samples)
                # print("np.concatenate(new_samples)",np.concatenate(new_samples))
                print(f"Execution time random walk: {t2 - t1:.6f} seconds")
                print(f"Execution time update ensemble: {t3 - t2:.6f} seconds")

    def run_external_queue(self, parallel=True, restart=False) -> None:
        """
        Run the Direct Search.

        Populates the following attributes:

        - **samples** (`NDArray`) - samples generated by the direct search.
        - **objectives** (`NDArray`) - objective function values for each sample.

        """
        # check which scheduler is used:
        if shutil.which("sbatch"):
            self.scheduler = "slurm"
            print("Detected slurm scheduler for job submission. Using slurm submission.")
        elif shutil.which("qsub"):
            self.scheduler = "pbs"
            print("Detected PBS scheduler for job submission. Using slurm submission.")
        else:
            raise RuntimeError("Neither Slurm (sbatch) nor PBS (qsub) detected on this system.")

        # initial random search
        if not restart:
            print("NAI - Initial Random Search")
            new_samples = self._initial_random_search()
            self._update_ensemble_external_queue(new_samples)
        else:
            print("Restarting NAI - skipping initial random search and using loaded samples and objectives as initial population.")

        n_jobs = min(self.nr, cpu_count()) if parallel else 1
        # print("cpu_count is",cpu_count())
        with Parallel(n_jobs=n_jobs) as _parallel: # this loop only parallelises the voronoi parameter search. Not needed in case the objective function takes MOST of the computational time.
            # main optimisation loop
            for _ in range(self.n):
                t1 = time.time()
                new_samples = self._resample_best_cells(_parallel)
                t2 = time.time()
                
                self._update_ensemble_external_queue(new_samples)
                t3 = time.time()
                # print("new_samples",new_samples)
                # print("np.concatenate(new_samples)",np.concatenate(new_samples))
                print(f"Execution time random walk: {t2 - t1:.6f} seconds")
                print(f"Execution time update ensemble: {t3 - t2:.6f} seconds")



    def objective(self, x: NDArray) -> float:
        return self._objective(x, *self.objective_args)

    def _initial_random_search(self) -> NDArray:
        return self.rngs[0].uniform(
            low=self.lower,
            high=self.upper,
            size=(self.ni, self.nd),
        )

    def _random_walk_in_voronoi(
        self,
        vk: NDArray,
        k: int,
        rng: np.random.Generator,
        n_samples: Union[int, None] = None,
    ) -> NDArray:
        """
        Uniform random walk (Gibbs sampler) inside the Voronoi cell of vk,
        following NA_sample in Sambridge's NA Fortran code (Sambridge 1999, I).

        The walk starts at the cell centre vk and continues from the previous
        sample; each new sample is the result of one full sweep over all axes,
        starting from a randomly chosen axis. Distances are measured in the
        Cm-scaled metric, i.e. each parameter is scaled by its range.

        Args:
            vk: centre (model) of the Voronoi cell to resample
            k: index of vk in self.samples
            rng: random number generator for this walk
            n_samples: number of samples to generate (default self.nspnr)
        """
        if n_samples is None:
            n_samples = self.nspnr
        new_samples = np.empty((n_samples, self.nd))
        old_samples = self.samples[: self.np]

        xA = vk.copy()  # walk starts at the cell centre
        # squared (Cm-scaled) distance from xA to all cells
        d2 = np.sum(self.Cm * (xA - old_samples) ** 2, axis=1)
        i = rng.integers(self.nd)  # random starting axis

        for step in range(n_samples):
            for _ in range(self.nd):  # one sweep over all axes
                # remove axis-i component -> squared perpendicular distance
                # of every cell to the axis through xA parallel to axis i
                # (cf. NNupdate_dlist in Sambridge's NA Fortran code)
                d2 -= self.Cm[i] * (xA[i] - old_samples[:, i]) ** 2
                dk2 = d2[k]  # perpendicular distance of cell centre to axis

                # eqn (19) Sambridge 1999, generalised to the Cm-scaled metric:
                # x_ji = 0.5 * [v_ki + v_ji + (d_k^2 - d_j^2) / (Cm_i (v_ki - v_ji))]
                # Cells with v_ji == v_ki (including k itself) have a boundary
                # parallel to the axis and never intersect it, so skip them.
                vki = vk[i]
                vji = old_samples[:, i]
                b = self.Cm[i] * (vki - vji)
                valid = b != 0
                xji = 0.5 * (vki + vji[valid] + (dk2 - d2[valid]) / b[valid])

                # eqns (20, 21) Sambridge 1999: cells below v_ki along the axis
                # bound the cell from below, cells above bound it from above
                # (as in NNaxis_intersect in the Fortran code)
                below = vji[valid] < vki
                li = max(self.lower[i], np.max(xji[below], initial=-np.inf))
                ui = min(self.upper[i], np.min(xji[~below], initial=np.inf))
                xA[i] = rng.uniform(li, ui)

                # add back axis-i component using the NEW coordinate so that
                # d2 is again the full distance from the updated xA
                d2 += self.Cm[i] * (xA[i] - old_samples[:, i]) ** 2

                i = (i + 1) % self.nd  # next axis

            new_samples[step] = xA

        return new_samples

    def _resample_best_cells(self, _parallel: Parallel) -> NDArray:
        """
        Generate ns new samples by random walks in the Voronoi cells of the
        nr models with lowest objective. Returns an array of shape (ns, nd).
        """
        inds = self._get_best_indices()
        self._current_best_ind = inds[0]
        # Draw a fresh seed for each walk from the persistent per-cell
        # generators in the main process. Passing self.rngs directly to
        # joblib worker processes would not advance their state, so every
        # iteration would reuse the same random numbers.
        walk_rngs = [
            np.random.default_rng(rng.integers(2**63)) for rng in self.rngs
        ]
        new_samples = _parallel(
            delayed(self._random_walk_in_voronoi)(self.samples[k], k, rng, n)
            for k, rng, n in zip(inds, walk_rngs, self._samples_per_cell)
        )
        return np.concatenate(new_samples)

    def _get_best_indices(self) -> NDArray:
        # change any -inf to inf for sorting
        self.objectives = np.where(
            self.objectives == -np.inf, np.inf, self.objectives
        )
        # Random permutation before a stable sort so that models with equal
        # objective are picked in random order (cf. `jumble` in the Fortran
        # code) instead of always favouring the lowest index.
        perm = self._rng_order.permutation(len(self.objectives))
        order = np.argsort(self.objectives[perm], kind="stable")
        return perm[order[: self.nr]]

    def _update_ensemble(
        self, new_samples: NDArray, parallel: Union[Parallel, None] = None
    ) -> None:
        """
        Add a set of new samples to the ensemble and evaluate the objective
        (one forward model simulation per sample).

        Args:
            new_samples (NDArray): The new samples to add to the ensemble.
            parallel (Parallel, optional): A joblib Parallel instance used to
                run the ensemble of forward simulations in parallel. If None,
                the simulations are run serially.
        """
        n = new_samples.shape[0]
        self.samples[self.np : self.np + n] = new_samples

        if parallel is None:
            parallel = Parallel(n_jobs=1)

        self.objectives[self.np : self.np + n] = parallel(
            delayed(self.objective)(x) for x in new_samples
        )
        self.np += n

    def _update_ensemble_external(self, path,new_samples: NDArray):
        n = new_samples.shape[0]
        self.samples[self.np : self.np + n] = new_samples
        # print(new_samples[0])
        procs = []
        for i in range(n):
            proc = subprocess.Popen(["python","external_rosenbrock.py",str(tuple(new_samples[i])),str(i)]) 
            procs.append(proc)
        for p in procs:
            p.wait()
        for i in range(n):  
            with open(path + "/output"+str(i)+".json", "r") as f:
                data = json.load(f)
            misfit_i = data["misfit"]
            self.objectives[self.np+i] = misfit_i
            
        self.np += n

    def _update_ensemble_external_queue(self, new_samples: NDArray):
        # Submit SLURM jobs and collect job IDs
        n = new_samples.shape[0]
        self.samples[self.np : self.np + n] = new_samples
        job_ids = []
        print('new_samples',new_samples)
        script =  self.parentdir + '/' + 'SingleRun.sh'

        #!!! submit jobs
        # first create new folders, then submit jobs
        for i in range(n):
            iterationstr = 'Model'+str(self.np + i)
            os.makedirs(self.singlerundir + '/' + iterationstr, exist_ok=True) # make new folder for model
            with open(self.singlerundir + '/' + iterationstr +'/variables.txt', 'w') as f: # write new_sample to file
                f.write(str(new_samples[i]))

        for i in range(n):
            iterationstr = 'Model'+str(self.np + i)
            print('submitting job with i=',i)
            if self.scheduler == "pbs":
                result = subprocess.run(["qsub", '-F', f"{self.parentdir} {self.singlerundir} {iterationstr}", script], capture_output=True, text=True) # this script needs to run a job, do post-proc, and copy the resulting misfit back to the parent folder
                match = re.match(r"(\d+)", result.stdout.strip())
            elif self.scheduler == "slurm":
                # Slurm returns: "Submitted batch job 123456"
                result = subprocess.run(["sbatch", "--export=ALL", script, self.parentdir, self.singlerundir, iterationstr], capture_output=True, text=True)  # this script needs to run a job, do post-proc, and copy the resulting misfit back to the parent folder
                #time.sleep(5)
                match = re.search(r"Submitted batch job (\d+)", result.stdout)
            else:
                raise RuntimeError("Neither Slurm (sbatch) nor PBS (qsub) scheduler provided.")


            if match:
                job_id = match.group(1)
                job_ids.append(job_id)
                print(f"Submitted {script} as job {job_id}")
            else:
                print(f"Failed to submit {script}:\n{result.stderr}")
                print(result.stderr)

         #!!! Wait that all jobs are completed
        print("Waiting for jobs to finish...")
        while jobs_running(job_ids,self.scheduler): # slurm or pbs
            # print("Still running...")
            time.sleep(30)  # Wait 10 seconds before checking again
        print("All queue jobs completed.")

        #!!! Load computed misfit and populate self.objectives with computed misfits
        for i in range(n):
            filename = self.singlerundir + '/Model'+str(self.np + i) + '/misfit.txt'
            loaded_misfit = read_misfit(filename=filename)
            self.objectives[self.np+i] = loaded_misfit
            
        self.np += n

        #!!! Now next iteration of parameter-search can start.
