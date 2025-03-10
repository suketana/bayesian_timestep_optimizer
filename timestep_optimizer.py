import copy
import json
import openfts
import os
import shutil
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from multiprocessing import Pool

from openfts.timestep_optimizer.bayes_opt_search import BayesOptSearch
from openfts.timestep_optimizer.grid_search import GridSearch
from openfts.timestep_optimizer.manual_search import ManualSearch

class TimestepOptimizer:
    ''' 
        TimestepOptimizer is a python object which finds the optimal timestep 
        and relaxation coefficients (lambdas) for OpenFTS systems.

        :param fts: OpenFTS object specifying the system to be optimized.
    '''
    def __init__(self, fts):
        self._validate_fts(fts)
        self.completed_jobs = 0
        self.fts = fts
        self.interaction_eigenvalues = self._get_interaction_eigenvalues()
        self.lambdas_evaluated = []
        self.lambdas_performance = []
        self.lambdas_outcome = []
        self.lambdas_operators = []
        self.nfields = len(fts.params['driver']['field_updater']['lambdas'])
        self.runtime_mode = fts.get_runtime_mode()
        self.walltime = 0.  #  Seconds.
        self._root_directory = "TimestepOptimizer"
        self._search_method = None

    def get_results(self):
        ''' 
            Get the results of TimestepOptimizer. The results are formatted as
            the following list-containing tuple: (lambdas evaluated, 
            their performance, their outcome, their operators).
        '''
        return (self.lambdas_evaluated, self.lambdas_performance, 
                self.lambdas_outcome, self.lambdas_operators)

    def plot_results(self, plot_name='fig', show=False, step=None):
        ''' 
            Plot a heatmap of TimestepOptimizer's results. This is currently 
            only implemented for systems having 2 fields. 

            :param str plot_name: The file name for the plot.
            :param bool show: Specifies whether to show the plot to the user.
            :param int step: The evaluation step at which to plot results. If not given, all results are plotted. For example, plotting at evaluation step 5 plots the first 5 results.

        '''

        # Check that TimestepOptimizer has nfields == 2.

        if self.nfields != 2:
            print('plot_results is only implemented for nfields == 2 systems.')
            return None

        # Convert results to numpy arrays.

        lambdas = np.asarray(self.lambdas_evaluated)
        performances = np.asarray(self.lambdas_performance)
        outcomes = np.asarray(self.lambdas_outcome)

        # If BayesOptSearch was run, use all possible lambdas for the lambda
        # mesh grid. Otherwise, use the default lambdas.

        if self._search_method.name == 'BayesOptSearch':
            lambdas_tmp = self._search_method._generate_possible_lambdas()
            lambdas_tmp = np.asarray(lambdas_tmp)
        else:
            lambdas_tmp = lambdas

        # Create a grid of lambda values and allocate memory for the
        # performance and outcome grids.

        lam_arr = np.unique(np.sort(lambdas_tmp.flatten()))
        lam1s, lam2s = np.meshgrid(lam_arr, lam_arr, indexing='ij')
        performances_grid = np.zeros(lam1s.shape)
        outcomes_grid = np.zeros(lam1s.shape).astype(outcomes.dtype)
        
        # Get the minimum and maximum performance.

        inds = np.where((outcomes == 'converged') |\
                        (outcomes == 'equilibrated'))[0]
        if inds.size == 0: 
            vmin = None
            vmax = None
        else:
            vmin = performances[inds].min()
            vmax = performances[inds].max()

        # If step is given, select the performances and outcomes to plot.

        if step:
            performances = performances[:step]
            outcomes = outcomes[:step]

        # Match each performance and outcome to the lambda grid.

        for k in range(performances.size):
            lam1, lam2 = lambdas[k]
            sqdist = (lam1s - lam1) ** 2 + (lam2s - lam2) ** 2
            indices = np.unravel_index(np.argmin(sqdist), sqdist.shape)
            i, j = indices
            performances_grid[i][j] = performances[k]
            outcomes_grid[i][j] = outcomes[k]

        # Set the unevaluated lambdas to have a performance of np.nan and a 
        # outcome 'not evaluated'.

        inds = np.where(performances_grid == 0)
        performances_grid[inds] = np.nan
        outcomes_grid[inds] = 'not evaluated'
        
        # Transform each lambda value into its product with the timestep.

        timestep = self.fts.params['driver']['dt']
        lam_arr *= timestep
        lam1s *= timestep
        lam2s *= timestep

        # Create a matplotlib figure.

        fig = plt.figure(dpi=125)
        ax = fig.add_subplot(1, 1, 1)
        fig.set_size_inches(4.3, 3.3)
        ax.set_xlabel(r'$\lambda_{1} \Delta t$')
        ax.set_xscale('log')
        ax.set_xlim([lam_arr.min(), lam_arr.max()])
        ax.set_ylabel(r'$\lambda_{2} \Delta t$')
        ax.set_yscale('log')
        ax.set_ylim([lam_arr.min(), lam_arr.max()])
        shading = 'nearest'
        
        # Plot the diverged data.

        cmap = LinearSegmentedColormap.from_list("", [(0, 0, 0), (0, 0, 0)])
        performances_grid_tmp = np.copy(performances_grid)
        inds = np.where(outcomes_grid != 'diverged')
        performances_grid_tmp[inds] = np.nan
        ax.pcolormesh(lam1s, lam2s, performances_grid_tmp, shading=shading, 
                      cmap=cmap)

        # Plot the reached maximum nsteps data.

        a = 0.50
        cmap = LinearSegmentedColormap.from_list("", [(a, a, a), (a, a, a)])
        performances_grid_tmp = np.copy(performances_grid)
        inds = np.where(outcomes_grid != 'reached maximum nsteps')
        performances_grid_tmp[inds] = np.nan
        ax.pcolormesh(lam1s, lam2s, performances_grid_tmp, shading=shading, 
                      cmap=cmap)

        # Plot the converged/equilibrated data.

        cmap = plt.cm.get_cmap('YlOrBr')
        cmap = cmap(np.linspace(0.33, 1.00, 256))
        cmap = LinearSegmentedColormap.from_list('cmap', cmap)
        performances_grid_tmp = np.copy(performances_grid)
        inds = np.where((outcomes_grid == 'diverged') |\
                        (outcomes_grid == 'reached maximum nsteps') |\
                        (outcomes_grid == 'not evaluated'))
        performances_grid_tmp[inds] = np.nan
        if vmin:
            cplot = ax.pcolormesh(lam1s, lam2s, performances_grid_tmp, 
                                  shading=shading, cmap=cmap, 
                                  norm=LogNorm(vmin=vmin, vmax=vmax))
            cbar = fig.colorbar(cplot, ax=ax)
            if self.fts.params['driver']['type'] == 'SCFT':
                cbar.set_label('nsteps to convergence')
            elif self.fts.params['driver']['type'] == 'ComplexLangevin':
                cbar.set_label('nsteps to equilibrium')
            else:
                print('Error: Unknown runtime mode for the OpenFTS object')
                exit(1)

        # Finish formatting the plot.

        plt.tight_layout()
        plt.savefig(plot_name)
        if show:
            plt.show()
        plt.close()

    def run(self, cleanup=True, dynamic_timestep=False, freq_restart=10, 
            from_restart=False, nprocs=1, nreplicas=1, quick=False, 
            verbosity=1):
        ''' 
            Run TimestepOptimizer which evaluates the performance and outcome
            of each set of lambdas specified by the search method.
            
            :param bool cleanup: Specifies whether to clean up the current directory after running TimestepOptimizer. TimestepOptimizer often makes large directories for OpenFTS objects which do so as well.
            :param bool dynamic_timestep: Specifies whether to run with dynamic timesteps. When enabled, TimestepOptimizer checks for whether the optimal lambdas are near the bounds of lambdas searched. If so, TimestepOptimizer changes the timestep of the OpenFTS object and reruns.
            :param float freq_restart: Frequency to write restart files in minutes.
            :param bool from_restart: Specifies whether to resume from a restart file.
            :param int nprocs: Number of processes to use when running. When running on multiple CPUs, beneficial parallelization occurs when nprocs is greater than 2. When running on *n* GPUs, beneficial parallelization occurs there are *n + 1* CPUs available.
            :param int nreplicas: Number of replicas to run for each set of lambdas evaluated. The performance and outcome for a set of lambdas is equal to the replica average, but if a single replica diverges then the average is considered 'diverged'.
            :param bool quick: Specifies whether to run in 'quick' mode. Quick mode concurrently sets the maximum nsteps of the OpenFTS object to the nsteps of the best performing lambdas. This leads to quicker evaluations but less information about the non-optimal lambdas.
            :param int verbosity: Level of detail to write to the standard output.
        '''

        # Setup TimestepOptimizer for its run.

        assert(self._search_method != None),\
               "Search method not set, call set_search_method first"
        time_start = time.perf_counter()  # For measuring wall time.
        if from_restart:
            self._read_restart(verbosity)
        else:
            self._setup_run_directory()
        nevaluations = self._search_method.get_nevaluations()

        # Start running TimestepOptimizer.

        if verbosity > 0:
            print(f"Performing timestep optimization using {self._search_method.name}")
        lambdas_ind = self.completed_jobs
        self._search_method.remove_lambdas(self)
        if nprocs == 1:

            # Evaluate lambdas using a single process.
            
            while lambdas_ind < nevaluations:
                if verbosity > 1:
                    print(f"Evaluating lambdas {lambdas_ind + 1} / {nevaluations}",
                          end='\r',
                          flush=True)
                lambdas = self._search_method.get_next_lambdas(self)
                result = self._evaluate_lambdas(cleanup, lambdas, lambdas_ind, 
                                                nreplicas, quick)
                self.lambdas_evaluated.append(result[0])
                self.lambdas_performance.append(result[1])
                self.lambdas_outcome.append(result[2])
                self.lambdas_operators.append(result[3])
                lambdas_ind += 1
                self.completed_jobs += 1

                # Write a restart file if freq_restart has elapsed.

                time_elapsed = time.perf_counter() - time_start
                if time_elapsed / 60 >= freq_restart:
                    self.walltime += time_elapsed
                    self._write_restart(verbosity)
                    time_start = time.perf_counter()

        else:

            # Determine the number of process indices based on the OpenFTS
            # object's runtime mode.

            if self.runtime_mode == 'SERIAL':
                proc_inds = [x for x in range(nprocs - 1)]
            elif self.runtime_mode == 'CUDA': 
                proc_inds = [x for x in range(nprocs)]
            else:
                print('Error: Unknown runtime mode for the OpenFTS object')
                exit(1)

            # Evaluate lambdas using multiple processes (parallelization).

            jobs = []
            processes = len(proc_inds)
            with Pool(processes=processes) as pool:
                while self.completed_jobs < nevaluations:
                    while len(jobs) < processes and lambdas_ind < nevaluations:
                        lambdas = self._search_method.get_next_lambdas(self)
                        proc_ind = proc_inds.pop(0)
                        args = (cleanup, lambdas, lambdas_ind, nreplicas, 
                                quick, proc_ind)
                        job = pool.apply_async(self._evaluate_lambdas, args) 
                        jobs.append([job, proc_ind])
                        if verbosity > 1:
                            print(f"Evaluating lambdas {lambdas_ind + 1} / {nevaluations}",
                                  end='\r',
                                  flush=True)
                        lambdas_ind += 1
                        self._check_jobs(jobs, proc_inds)

                        # Make a restart file given freq_restart has elapsed.

                        time_elapsed = time.perf_counter() - time_start
                        if time_elapsed / 60 >= freq_restart:
                            self.walltime += time_elapsed
                            self._write_restart(verbosity)
                            time_start = time.perf_counter()

                    # Check jobs if nprocs jobs are running.

                    self._check_jobs(jobs, proc_inds)

        # Calculate and print the wall time of TimestepOptimizer, and clean up
        # the directory.

        if verbosity > 1:
            print()
        time_elapsed = time.perf_counter() - time_start
        self.walltime += time_elapsed
        if verbosity > 0:
            print(f"TimestepOptimizer took {self.walltime/60:0.2f} minutes in total")
        os.chdir('..')
        if cleanup:
            shutil.rmtree(self._root_directory, ignore_errors=True)

        # If no simulations converged, alert the user and exit the run command.
        # Otherwise, print a summary of the key results.

        if all(x == 'diverged' or x == 'reached maximum nsteps'\
               for x in self.lambdas_outcome):
            print("Zero converged/equilibrated lambdas")
            return 1
        if verbosity > 0:
            self._summarize_key_results()

        # If dynamic timestep is enabled, check for optimal lambdas near the
        # bounds of lambdas evaluated. If true, change the timestep of the
        # OpenFTS object and run TimestepOptimizer again.

        if dynamic_timestep:
            factor = 5 # Currently hardcoded.
            if 'Yes' in self._check_lambdas_near_bounds():
                if 'lower' in self._check_lambdas_near_bounds():
                    self.fts.params['driver']['dt'] /= factor
                    self.lambdas_evaluated = [[lam * factor for lam in lambdas] for lambdas in self.lambdas_evaluated]
                if 'upper' in self._check_lambdas_near_bounds():
                    self.fts.params['driver']['dt'] *= factor
                    self.lambdas_evaluated = [[lam / factor for lam in lambdas] for lambdas in self.lambdas_evaluated]
                if verbosity > 0:
                    print(f"\n---------------------------------------------\n")
                    print(f"Optimal lambdas are near bounds")
                    print(f"Trying new timestep {self.fts.params['driver']['dt']}")
                self.completed_jobs = 0
                self.set_search_method(self._search_method.name,
                                       **self._search_method.kwargs)
                self.run(dynamic_timestep=True, freq_restart=freq_restart, 
                         from_restart=False, nprocs=nprocs, quick=quick,
                         verbosity=verbosity)

        # Check the consistency of converged/equilibrated runs.

        driver_type = self.fts.params['driver']['type']
        if driver_type == 'SCFT':
            self._check_SCFT_runs()
        elif driver_type == 'ComplexLangevin':
            # FIXME add a method for CL
            pass

    def set_search_method(self, method_name, **method_kwargs):
        ''' 
            Set the search method for TimestepOptimizer.
            
            :param str method_name: The name of the search method to use. The currently available search methods are BayesOptSearch, GridSearch, and ManualSearch.
            :param \*\*method_kwargs: Keyword arguments for the method being set. For example, setting GridSearch as the search method can be achieved by calling set\_search\_method('GridSearch', min\_lambda=0.05, max\_lambda=50, points\_per\_lambda=60).
        '''
        assert(method_name in ['BayesOptSearch', 'GridSearch', 'ManualSearch']),\
               f"Search method {method_name} not found"
        if method_name == 'BayesOptSearch':
            self._search_method = BayesOptSearch(method_kwargs, self.nfields)
        if method_name == 'GridSearch':
            self._search_method = GridSearch(method_kwargs, self.nfields)
        if method_name == 'ManualSearch':
            self._search_method = ManualSearch(method_kwargs, self.nfields)

    def write_results(self, write_operators=True):
        ''' 
            Write the current results of TimestepOptimizer to a json file.

            :param bool write_operators: Specifies whether or not to write operators in the json file. For OpenFTS objects with driver type 'ComplexLangevin' and many outputted steps, writing operators can result in a large json file. 
        '''
        results_data = {}
        results_data['optimal timestep'] = self.fts.params['driver']['dt']
        results_data['lambdas evaluated'] = self.lambdas_evaluated
        results_data['lambdas performance'] = self.lambdas_performance
        results_data['lambdas outcome'] = self.lambdas_outcome
        if write_operators:
            results_data['lambdas operators'] = self.lambdas_operators
        with open('results.json', 'w') as f:
            json.dump(results_data, f, indent=2)

    def _calc_nsteps_to_equilibrium(self, operators, start=0.5):
        ''' 
            Calculate the nsteps needed to reach equilibrium for an OpenFTS
            object with driver type 'ComplexLangevin'. 

            :param float start: Specifies what percent of operator data to start averaging from. Should be between 0 and 1. For example, a value of 0.4 averages the last 60% of data.
        '''

        average_ops = openfts.average_ops(operators,start=start)
        std_ops = openfts.std_ops(operators,start=start)
        mu0_data = operators['mu_0.real']
        data_length = len(mu0_data)
        equil_mu0 = average_ops['mu_0.real']
        std_mu0 = std_ops['mu_0.real']
        output_freq = operators['step'][-1] - operators['step'][-2]

        # All pressure, mu real operators have to be positive
        #has_negative_ops = any(value < 0 for key, value in average_ops.items() \
        #                        if 'P.real' in key or (key.startswith('mu_') and key.endswith('.real')))

        #negative_operator_count = np.sum(mu0_data < 0) + np.sum(operators['P.real'] < 0)


        # Extract values from keys containing 'P.real' and both 'mu' and '.real'
        ops_values = []
        for key, value in operators.items():
            if 'mu' in key and '.real' in key:
                ops_values.append(value)
            if key == 'P.real':
                ops_values.append(value)

        # Combine all values into a single NumPy array
        combined_values = np.concatenate(ops_values)

        # Count the number of negative values
        negative_operator_count = np.sum(combined_values < 0)

        if negative_operator_count > 0:
            return -1
        else:
            #equil_ndumps = openfts.detect_equilibrium_robust(mu0_data, equil_mu0, std_mu0)

            ## Check if equilibrium occurs before operator averaging starts
            #if equil_ndumps > int(data_length * start):
            #    return -1
            #else:
            #corr_time_dict = openfts.calc_stats(mu0_data[equil_ndumps:])

            # If initializing from converged fields
            corr_time_dict = openfts.calc_stats(mu0_data)
            corr_time = corr_time_dict['kappa']
            #equil_nsteps = equil_ndumps * output_freq
            equil_nsteps = corr_time * output_freq
            return equil_nsteps 

    def _check_lambdas_near_bounds(self):
        ''' Check for optimal lambdas near the bounds of lambdas evaluated. '''
        all_lambdas = [lam for lambdas in self.lambdas_evaluated for lam in lambdas]
        min_lambda = min(all_lambdas)
        max_lambda = max(all_lambdas)
        best_lambda_ind = self.lambdas_performance.index(min(self.lambdas_performance))
        best_lambdas = self.lambdas_evaluated[best_lambda_ind]
        if any(lam <= min_lambda * 4 for lam in best_lambdas):
            return 'Yes, lower'
        if any(lam >= max_lambda / 4 for lam in best_lambdas):
            return 'Yes, upper'
        return 'No'

    def _check_jobs(self, jobs, proc_inds):
        ''' 
            Check the status of jobs running asynchronously. 
             
            :param list jobs: The list of jobs currently running.
            :param list proc_inds: Indices of processes running the asynchronous jobs.
        '''
        for job in jobs:
            if job[0].ready():
                result = job[0].get()
                self.lambdas_evaluated.append(result[0])
                self.lambdas_performance.append(result[1])
                self.lambdas_outcome.append(result[2])
                self.lambdas_operators.append(result[3])
                jobs.remove(job)
                self.completed_jobs += 1
                proc_inds.append(job[1])

    def _check_SCFT_runs(self):
        ''' Check that each converged SCFT run has the same Hamiltonian. '''
        tolerance = 1e-5
        values = []
        for i, operators in enumerate(self.lambdas_operators):
            if self.lambdas_outcome[i] == 'diverged':
                continue
            elif self.lambdas_outcome[i] == 'reached maximum nsteps':
                continue
            values.append(operators['H.real'])
        for value in values:
            if abs(value - values[0]) > tolerance:
                print('Warning: Lambdas evaluated have inconsistent H.real')
                break

    def _evaluate_lambdas(self, cleanup, lambdas, lambdas_ind, nreplicas, quick, 
                          proc_ind=0):
        ''' 
            Evaluate the lambdas' performance and outcome for an OpenFTS 
            object. The lambdas' performance is the number of steps OpenFTS
            took to reach completion. If the system diverged, the performance
            is set to two times the maximum number of steps specified by the 
            OpenFTS object. The lambdas' outcome denotes the result of the 
            OpenFTS object ran with the lambdas. If multiple replicas are run,
            then the performance and outcome are the average of the replicas,
            except if a single replica diverges in which case the lambdas are
            considered 'diverged'.
        '''

        # If the OpenFTS object is running on a GPU, select a specific GPU.

        if self.runtime_mode == 'CUDA':
            os.environ['CUDA_VISIBLE_DEVICES'] = str(proc_ind)

        # Create a new directory for the lambdas' evaluation.

        dirname1 = f'lambdas_ind_{lambdas_ind:06}'
        os.mkdir(dirname1)
        os.chdir(dirname1)

        # Evaluate the lambdas for each replica.

        performance_list = []
        outcome_list = []
        operators_list = []
        for replica_ind in range(1, nreplicas + 1):

            # Create a new directory for the specific replica.

            dirname2 = f'replica{replica_ind}'
            os.mkdir(dirname2)
            os.chdir(dirname2)

            # Copy TimestepOptimizer's OpenFTS object and set its lambdas. If
            # quick, set the maximum nsteps to the current best nsteps.

            ofts_obj = copy.deepcopy(self.fts)
            ofts_obj.params['driver']['field_updater']['lambdas'] = lambdas
            if quick and len(self.lambdas_performance) > 0:
                best_nsteps = min(self.lambdas_performance)
                if best_nsteps > ofts_obj.params['driver']['nsteps']:
                    pass  # This prevents a bug with diverged runs.
                else:
                    ofts_obj.params['driver']['nsteps'] = best_nsteps

            # Symlink a field initialization file if one is being used.

            try:
                if 'file' in ofts_obj.params['model']['initfields'].keys():
                    filepath = ofts_obj.params['model']['initfields']['file']
                    os.symlink(f'./../../../{filepath}', f'{filepath}')
            except KeyError:  # Field initializations are not specified.
                pass

            # Change the OpenFTS object's random seed.
            
            #ofts_obj.params['fieldlayout']['random_seed'] = replica_ind
            ofts_obj.params['fieldlayout']['random_seed'] = np.random.randint(0,9999)

            # Run the OpenFTS object and parse the output in a manner dependent
            # on the driver type (i.e. 'SCFT' or 'ComplexLangevin').

            driver_type = ofts_obj.params['driver']['type']
            if self._search_method.name == 'BayesOptSearch' and self._search_method.use_GridSearch_data:
                assert nreplicas == 1, 'nreplica has to equal 1 when reading GridSearch result file'
                results = self._read_GridSearch_json(ofts_obj, lambdas)
            else:
                if driver_type == 'SCFT':
                    results = self._run_SCFT(ofts_obj)
                elif driver_type == 'ComplexLangevin':
                    results = self._run_ComplexLangevin(ofts_obj)
                else:
                    print(f"Error: The OpenFTS object's driver type ({driver_type}) is currently not supported.")
                    exit(1)
            os.chdir('..')
            if cleanup:
                shutil.rmtree(dirname2, ignore_errors=True)
            performance_list.append(results[0])
            outcome_list.append(results[1])
            operators_list.append(results[2])

        # Average the replicas to get the performance, outcome, and operators.

        if 'diverged' in outcome_list:  # Set the average to 'diverged'.
            performance = ofts_obj.params['driver']['nsteps']
            outcome = 'diverged'
            operators = {}
        elif 'reached maximum nsteps' in outcome_list:
            performance = ofts_obj.params['driver']['nsteps']
            outcome = 'reached maximum nsteps'
            operators = self._organize_operators(operators_list)
        else:
            performance = sum(performance_list) / len(performance_list)
            if self._search_method.name == 'BayesOptSearch' and \
               performance > self._search_method.max_performance:
                outcome = 'reached maximum nsteps'
                performance = ofts_obj.params['driver']['nsteps']
            else:
                outcome = 'converged'
            operators = self._organize_operators(operators_list)

        # Clean up the directory and return the results.

        os.chdir('..')
        if cleanup:
            shutil.rmtree(dirname1, ignore_errors=True)
        return (lambdas, performance, outcome, operators)

    def _get_interaction_eigenvalues(self):
        ''' Get the interaction eigenvalues of the fts object. '''
        fts_temp = copy.deepcopy(self.fts)
        sys.stdout = open(os.devnull, 'w')
        fts_temp.initialize()
        sys.stdout = sys.__stdout__
        return fts_temp.get_model_interaction_eigenvalues()

    def _organize_operators(self, operators_list):
        ''' Create operator dictionary from list. '''

        keys = operators_list[0].keys()
        operators = {key: None for key in keys}
        for key in keys:
            value = operators_list[0][key]
            for operators in operators_list[1:]:
                value += operators[key]
            if len(operators_list[1:]) > 0:
                value /= len(operators_list[1:])
            operators[key] = value.tolist()
        return operators

    def _read_GridSearch_json(self,fts,lambdas,filename='result.GridSearch.json'):
        ''' Read GridSearch json file. '''

        # get directory location three directories prior to exit out of the 
        # TimestepOptimizer directory
        working_dir = os.path.join(*os.getcwd().split(os.sep)[:-3])
        with open('/'+working_dir+'/'+filename, 'r') as f:
            data = json.load(f)

        lambdas_from_file = data.get('lambdas')
        lambda_index = np.where(np.all(np.array(lambdas_from_file) == lambdas, 
                                    axis=1))[0]
        performance_all = data.get('CL equil nsteps')
        performance_lambda = performance_all[int(lambda_index)]
        if np.any(np.array(performance_lambda) == -1):
            outcome = 'diverged'
            performance = fts.params['driver']['nsteps']
            operators = {}
        elif np.any(np.array(performance_lambda) == 0):
            outcome = 'reached maximum nsteps'
            performance = fts.params['driver']['nsteps']
            operators = {}
        else:
            performance = np.average(performance_lambda)
            if self._search_method.name == 'BayesOptSearch' and \
                performance > self._search_method.max_performance:
                outcome = 'reached maximum nsteps'
                performance = fts.params['driver']['nsteps']
            else:
                outcome = 'equilibrated'
            operators = {}
        return (performance, outcome, operators)

    def _read_restart(self, verbosity):
        ''' Read a restart file from a previous run. '''
        if not(os.path.isdir(self._root_directory)):
            print("Error: No previous run exists")
            print("Set from_restart=False to start a new one")
            exit(1)
        os.chdir(self._root_directory)
        with open('restart.json', 'r') as restart_file:
            restart_data = json.load(restart_file)
            if verbosity > 0:
                print('Resuming from restart file ...')
            self.completed_jobs = restart_data['completed jobs']
            restart_dt = restart_data['fts parameters']['driver']['dt'] 
            if self.fts.params['driver']['dt'] != restart_dt:
                self.fts.params['driver']['dt'] = restart_dt
                if verbosity > 0:
                    print(f"The restart file has a different timestep = {restart_dt}")
                    print(f"Changing TimestepOptimizer's timestep to {restart_dt}")
            assert(self.fts.params == restart_data['fts parameters']),\
                   "current fts object is different from the restart file's"
            self.lambdas_evaluated = restart_data['lambdas evaluated']
            self.lambdas_performance = restart_data['lambdas performance']
            self.lambdas_outcome = restart_data['lambdas outcome']
            self.lambdas_operators = restart_data['lambdas operators']
            search_method = [self._search_method.name, 
                             self._search_method.kwargs]
            assert(search_method == restart_data['search method']),\
                   "current search method is different from the restart file's"
            self.walltime = restart_data['wall time']
            dir_number = 0
            while True:
                dir_name = f'previous_run_{dir_number:03}'
                if not(os.path.exists(dir_name)):
                    os.makedirs(dir_name)
                    break
                dir_number += 1
            for directory in os.listdir():
                if any(string in directory for string in ('lambdas_ind', 'restart.json')):
                    shutil.move(directory, dir_name)

    def _run_ComplexLangevin(self, fts):
        ''' Run an OpenFTS object with driver type 'ComplexLangevin'. '''
        try:
            fts.run(logfile='run.log')
            operators = openfts.get_scalar_operators(fts, mode='timeseries')
            nsteps_to_eq = self._calc_nsteps_to_equilibrium(operators)
            if nsteps_to_eq > -1:
                performance = nsteps_to_eq
                outcome = 'equilibrated'
            else:
                performance = fts.params['driver']['nsteps']
                outcome = 'reached maximum nsteps'
        except RuntimeError:  # OpenFTS diverged.
            performance = fts.params['driver']['nsteps']
            outcome = 'diverged'
            operators = {}
        return (performance, outcome, operators)

    def _run_SCFT(self, fts):
        ''' Run an OpenFTS object with driver type 'SCFT'. '''
        try:
            fts.run(logfile='run.log')
            operators = openfts.get_scalar_operators(fts, mode='final')
            with open('STATUS', 'r') as f:
                run_status = f.read()
            if run_status == '2':  # OpenFTS converged.
                performance = operators['step']
                outcome = 'converged'
            else:             # OpenFTS ran for the maximum nsteps.
                performance = fts.params['driver']['nsteps']
                outcome = 'reached maximum nsteps'
        except RuntimeError:  # OpenFTS diverged.
            performance = fts.params['driver']['nsteps']
            outcome = 'diverged'
            operators = {}
        return (performance, outcome, operators)

    def _setup_run_directory(self):
        ''' Setup a directory within which to run TimestepOptimizer. '''
        if os.path.isdir(self._root_directory):
            print("Error: A previous run exists")
            print("Set from_restart=True to resume from it")
            exit(1)
        else:
            os.mkdir(self._root_directory)
            os.chdir(self._root_directory)

    def _summarize_key_results(self):
        ''' Summarize key results and print to the standard output. '''
        timestep = self.fts.params['driver']['dt']
        if timestep != int(timestep):
            print(f"Optimal timestep: {timestep:.4g}")
        else:
            print(f"Optimal timestep: {timestep:.1f}")
        lambdas_string = "["
        best_performance = min(self.lambdas_performance)
        best_index = self.lambdas_performance.index(best_performance)
        best_lambdas = self.lambdas_evaluated[best_index]
        for i in range(len(best_lambdas)):
            lam = best_lambdas[i]
            lambdas_string += f"{lam:.4g}" if lam != int(lam) else f"{lam:.1f}"
            lambdas_string += ", "
        lambdas_string = lambdas_string[:-2]
        lambdas_string += "]"
        print(f"Optimal lambdas: {lambdas_string}")

    def _write_restart(self, verbosity):
        ''' Write a restart file from the current run as a json file. '''
        restart_data = {}
        restart_data['completed jobs'] = self.completed_jobs
        restart_data['fts parameters'] = self.fts.params
        restart_data['lambdas evaluated'] = self.lambdas_evaluated
        restart_data['lambdas performance'] = self.lambdas_performance
        restart_data['lambdas outcome'] = self.lambdas_outcome
        restart_data['lambdas operators'] = self.lambdas_operators
        restart_data['search method'] = [self._search_method.name,
                                         self._search_method.kwargs]
        restart_data['wall time'] = self.walltime
        with open('restart.json', 'w') as f:
            json.dump(restart_data, f, indent=2)
        if verbosity > 1:
            print()
        if verbosity > 0:
            print()
            print('Restart file written')
            print()

    def _validate_fts(self, fts):
        ''' Validate the OpenFTS object before running TimestepOptimizer. '''
        assert('lambdas' in fts.params['driver']['field_updater']),\
               "lambdas must be defined in fts.field_updater"
        # FIXME test unnecessary with current runtime mode implementation. Rework when get_runtime_mode is updated
        #assert(fts.get_runtime_mode() != 'unspecified'),\
        #       "fts.runtime_mode must be called before TimestepOptimizer"

