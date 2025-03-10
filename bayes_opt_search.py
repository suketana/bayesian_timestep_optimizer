import numpy as np
import sklearn.gaussian_process as gp
import random
from copy import deepcopy
from math import erf, log10, pi, sqrt

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from matplotlib.colors import LogNorm, LinearSegmentedColormap

from openfts.timestep_optimizer.search_method import SearchMethod

class BayesOptSearch(SearchMethod):
    ''' 
        BayesOptSearch is a search method used by TimestepOptimizer.
        BayesOptSearch uses Bayesian optimization to efficiently select lambdas
        to evaluate.

        The keyword arguments for BayesOptSearch are given below.
        
        :param int lambdas_per_gpr: The number of lambdas evaluated per run of the gaussian process regressor (gpr). Lower values lead to a more efficient selection of lambdas to evaluate at the cost of a greater computational cost due to running the gpr more often. This parameter has a default value of 1.
        :param float min_lambda: The minimum lambda to evaluate.
        :param float max_lambda: The maximum lambda to evaluate.
        :param int nevaluations: The number of lambdas to evaluate in total with BayesOptSearch.
        :param str init_type: The method for choosing initial points. 'SpaceFilling' chooses the initial points in a stochastic space filling fashion. 'eig_sqrt' (square root of eigenvalue line initialization) and 'eig' (eigenvalue line initialization) do the same but restricted to their respective lines. 
        :param int nevaluations_initial: The number of lambdas to evaluate before running Bayesian optimization. These points are randomly chosen and help seed the algorithm. This parameter has a default value of 20.
        :param int points_per_lambda: The number of points available to evaluate between and including the minimum and maximum lambda. Higher values increase the resolution of the search but also the computational cost.
        :param float xi: Parameter which balances BayesOptSearch's exploration (i.e. sampling points far away from known points) versus exploitation (i.e. sampling points around known points). Higher values of xi increase exploration, while lower values increase exploitation.
        :param bool use_GridSearch_data: Set to true if GridSearch data exists.
        :param list/ndarray lambdas: A python list or 2D numpy array specifying the lambdas to evaluate. If provided, BayesOptSearch chooses from these lambdas rather than the meshgrid parametrized by min_lambda, max_lambda, and points_per_lambda.
        :param int max_converged_ninit: The maximum number of converged initial points. The default value is nevaluations_initial which disables this feature.
        :param int max_performance: The highest performance allowed by BayesOptSearch. If some measured performance is higher than max_performance, the run is considered diverged. This feature is useful for ComplexLangevin systems where the maximum nsteps does not set a maximum performance.
    '''
    def __init__(self, kwargs, nfields):
        super().__init__(kwargs, nfields)
        self._required_args = {"min_lambda":"[int, float]", "max_lambda":"[int, float]", "nevaluations":"int", "points_per_lambda":"int", "init_type":"str"}
        self._validate_kwargs()
        if 'lambdas_per_gpr' in kwargs:
            self.lambdas_per_gpr = kwargs['lambdas_per_gpr']
        else:
            self.lambdas_per_gpr = 1
        self.max_lambda = kwargs['max_lambda']
        self.min_lambda = kwargs['min_lambda']
        self.nevaluations = kwargs['nevaluations']
        self.init_type = kwargs['init_type']
        if 'nevaluations_initial' in kwargs:
            self.nevaluations_initial = kwargs['nevaluations_initial']
        else:
            self.nevaluations_initial = 10
        if 'max_converged_ninit' in kwargs:
            self.max_converged_ninit = kwargs['max_converged_ninit']
        else:
            self.max_converged_ninit = self.nevaluations_initial
        self.points_per_lambda = kwargs['points_per_lambda']
        if 'xi' in kwargs:
            self.xi = kwargs['xi']
        else:
            self.xi = 0
        if 'max_performance' in kwargs:
            self.max_performance = kwargs['max_performance']
        else:
            self.max_performance = np.inf
        if 'lambdas' in kwargs:
            if isinstance(kwargs['lambdas'], np.ndarray):
                kwargs['lambdas'] = kwargs['lambdas'].tolist()
            self._possible_lambdas = kwargs['lambdas']
            self._manual_lambdas = True
        else:
            self._manual_lambdas = False
            self._possible_lambdas = self._generate_possible_lambdas()
        assert(kwargs['nevaluations'] <= len(self._possible_lambdas)),\
               "Number of evaluations greater than the number of possible lambdas"
        if 'use_GridSearch_data' in kwargs:
            self.use_GridSearch_data = kwargs['use_GridSearch_data']
        else:
            self.use_GridSearch_data = False
        self.name = 'BayesOptSearch'
        kernel = gp.kernels.Matern(length_scale=1.0, length_scale_bounds='fixed', nu=0.5)
        self._gpr = gp.GaussianProcessRegressor(kernel=kernel)
        self._i = 0
        self._ran_lambdas = []

    def get_next_lambdas(self, timestep_optimizer):
        ''' 
            Get the next lambdas to evaluate. For BayesOptSearch, Bayesian
            optimization is used to select new lambdas after an initial set of
            lambdas are evaluated.

            :param  timestep_optimizer: The TimestepOptimizer object running BayesOptSearch.
        '''
        if not self._ran_lambdas:  # Get the initial value for the ran lambdas.
            self._ran_lambdas = deepcopy(timestep_optimizer.lambdas_evaluated)
        lambdas_outcome = deepcopy(timestep_optimizer.lambdas_outcome)
        lambdas_evaluated = deepcopy(timestep_optimizer.lambdas_evaluated)
        lambdas_performance = deepcopy(timestep_optimizer.lambdas_performance)
        if len(self.lambdas) == 0:
            if len(self._ran_lambdas) > len(lambdas_evaluated):  # If parallel.
                if len(lambdas_performance) > 0:
                    constant = sum(lambdas_performance) /\
                               len(lambdas_performance)
                else:
                    constant = 1
                for lambdas in self._ran_lambdas:
                    if lambdas not in lambdas_evaluated:
                        lambdas_evaluated.append(lambdas)     # Constant liar
                        lambdas_performance.append(constant)  # approximation.
            nlambdas_run = len(self._ran_lambdas)
            nconverged = lambdas_outcome.count('converged')
            if nlambdas_run < self.nevaluations_initial and \
               nconverged < self.max_converged_ninit:
                self._select_initial_lambdas(timestep_optimizer)
            else:
                self._select_next_lambdas(lambdas_evaluated, 
                                          lambdas_performance)
        return self.lambdas.pop(0)

    def get_nevaluations(self):
        ''' 
            Get the number of lambdas left to evaluate. For BayesOptSearch,
            this is set by the nevaluations keyword argument.
        '''
        return self.nevaluations

    def remove_lambdas(self, timestep_optimizer):
        ''' 
            Remove lambdas from the search space. For BayesOptSearch, this also
            reduces nevaluations.

            :param  timestep_optimizer: The TimestepOptimizer object running BayesOptSearch.
        '''
        lambdas_evaluated = timestep_optimizer.lambdas_evaluated
        self._possible_lambdas = [x for x in self._possible_lambdas\
                                  if x not in lambdas_evaluated]
        self.nevaluations -= timestep_optimizer.completed_jobs

    def _calc_expected_improvement(self, means, stdevs, obj_fun):
        ''' 
            Calculate the expected improvement [acquisition] function. 

            :param ndarray means: The means of estimations for unknown points of the objective function.
            :param ndarray stdevs: The standard deviations of estimations for unknown points of the objective function.
            :param list obj_fun: The objective function to maximize.
        '''
        mu_sample_opt = np.max(obj_fun)
        imp = means - mu_sample_opt - self.xi
        Z = imp / stdevs
        term1 = imp * norm.cdf(Z)
        term2 = stdevs * norm.pdf(Z)
        ei = term1 + term2
        ei[stdevs == 0.0] = 0.0 
        return ei, term1, term2

    def _generate_possible_lambdas(self):
        ''' 
            Generate a list of lambdas which BayesOptSearch can choose from.
            This list contains every permutation of lambdas contained within a
            logspaced mesh grid.
        '''
        min_power = log10(self.min_lambda)
        max_power = log10(self.max_lambda)
        lambda_list = np.logspace(min_power, max_power, 
                                  num=self.points_per_lambda).tolist()
        lambdas = np.array(np.meshgrid(*[lambda_list] * self.nfields))
        lambdas = lambdas.T.reshape(-1, self.nfields).tolist()
        return lambdas

    def _select_initial_lambdas(self, timestep_optimizer):
        ''' 
            Select the initial lambdas to evaluate. Bayesian optimization
            requires knowing the performance of a few lambdas before it can
            make efficient suggestions. Initial lambdas are chosen based on the
            initialization type. Eigenvalue based methods are only valid when
            all eigenvalues are nonzero and the lambdas are not manually 
            provided.
        '''

        # Check compatibility for eigenvalue methods.

        if 'eig' in self.init_type: 
            if self._manual_lambdas:
                print('Eigenvalue line initialization is not compatible with manual lambdas')
                print('Defaulting to a space filling initialization')
                self.init_type = 'SpaceFilling'
            evals = timestep_optimizer.interaction_eigenvalues
            if 0 in evals:
                print('Eigenvalue line initialization requires nonzero eigenvalues.')
                print('Defaulting to a space filling initialization')
                self.init_type = 'SpaceFilling'
            if 'sqrt' in self.init_type:
                evals = [sqrt(abs(x)) for x in evals]

        # Pull down information from past lambdas in order to space fill using
        # Bayesian Optimization. This requires setting each performance to
        # some high-valued constant.

        temp_evaluated = deepcopy(timestep_optimizer.lambdas_evaluated)
        temp_performance = deepcopy(timestep_optimizer.lambdas_performance)
        temp_performance = [1e6 for x in temp_performance]
        for lambdas in self._ran_lambdas:  # If parallel.
            if lambdas not in temp_evaluated:
                temp_evaluated.append(lambdas)
                temp_performance.append(1e6)

        # To choose along some ratio of eigenvalues, first generate the line
        # based on the ratio. This line is a parametric function as lam1 = 
        # p*sqrt(e1), ..., lami = p*sqrt(ei). The fastest and slowest changing
        # lambdas determines the bounds for the parametric function's parameter
        # p. Once generated, choose lambdas in a space filling fashion from the
        # eigenvalue line and find the lambda closest to each one among 
        # possible lambdas.

        if 'eig' in self.init_type:
            dt = timestep_optimizer.fts.params['driver']['dt']
            p_min = self.min_lambda / min(evals)
            p_max = self.max_lambda / max(evals)
            ps = np.logspace(log10(p_min), log10(p_max), 
                             num=self.points_per_lambda).tolist()
            if not temp_evaluated:  # No points tried yet.
                chosen_p = random.choice(ps)
            else:
                ps_for_gpr = [[log10(p)] for p in ps]
                temp_evaluated = [[x[0] / evals[0]] for x in temp_evaluated]
                best_ind = self._select_next_lambdas(temp_evaluated, 
                                                     temp_performance,
                                                     choice_space=ps_for_gpr,
                                                     initialization=True)
                chosen_p = ps[best_ind]
            chosen_lambdas = [chosen_p * x for x in evals]
            distances = []
            for lambdas in self._possible_lambdas:
                distance = sum([(chosen_lambdas[j] - lambdas[j]) ** 2 \
                                for j in range(len(lambdas))])
                distances.append(distance)
            ind = distances.index(min(distances))
            lambdas = self._possible_lambdas.pop(ind)
            self.lambdas.append(lambdas)
            self._ran_lambdas.append(lambdas)
            ps.remove(chosen_p)
            if len(ps) == 0:  # If nevaluations_initial > points_per_lambda.
                ps = np.logspace(log10(p_min), log10(p_max), 
                                 num=self.points_per_lambda).tolist()

        # Otherwise, choose a random initial point and then choose in a space
        # filling fashion by using Bayesian optimization in the limit of all
        # equal points (i.e. explorative).

        else: 
            if not temp_evaluated:  # No points tried yet.
                ind = np.random.randint(0, len(self._possible_lambdas))
                lambdas = self._possible_lambdas.pop(ind)
                self.lambdas.append(lambdas)
                self._ran_lambdas.append(lambdas)
            else:
                best_ind = self._select_next_lambdas(temp_evaluated, 
                                                     temp_performance,
                                                     choice_space=np.log10(self._possible_lambdas),
                                                     initialization=True)
                lambdas = self._possible_lambdas.pop(best_ind)
                self.lambdas.append(lambdas)
                self._ran_lambdas.append(lambdas)

    def _select_next_lambdas(self, lambdas_evaluated, lambdas_performance,
                             choice_space=None, initialization=False):
        ''' 
            Select the next lambdas to evaluate using Bayesian optimization. 
            Bayesian optimization uses an acquisition function (acq_fun) to 
            determine the next point to acquire. acq_fun requires data from a 
            gaussian process regressor (self._gpr), which estimates the means 
            and standard deviations of unevaluated points of an objective 
            function (obj_fun). The current acquisition function is the 
            expected improvement function.

            :param list lambdas_evaluated: The list of lambdas currently evaluated.
            :param list lambdas_performance: The performance of each lambdas evaluated.
            :param ndarray choice_space: The array of values to choose from.
            :param bool initialization: Specifies if this is used to initialization.
        '''
        if choice_space is None:  # Choose from the lambdas available.
            choice_space = np.log10(self._possible_lambdas)
        obj_fun = [1 / x for x in lambdas_performance]
        obj_min = min(obj_fun)
        obj_max = max(obj_fun)
        if obj_min != obj_max:
            obj_fun = [(x - obj_min) / (obj_max - obj_min) for x in obj_fun]
            obj_mean = sum(obj_fun) / len(obj_fun)
            obj_fun = [x if x != 0 else obj_mean for x in obj_fun]
        self._gpr.fit(np.log10(lambdas_evaluated), obj_fun)
        if len(self._possible_lambdas) == 1:
            means = np.asarray([1.0])
            stdevs = np.asarray([1.0])
        else:
            means, stdevs = self._gpr.predict(choice_space, 
                                              return_std=True)
            if obj_min != obj_max:
                means = (means - means.min()) / (means.max() - means.min())
        acq_fun, term1, term2 = self._calc_expected_improvement(means, stdevs, obj_fun)
        # self.plot_fun(acq_fun, 'acquisition function', f'acq_{self._i:06}')
        # self.plot_fun(means, 'estimated mean', f'mean_{self._i:06}')
        # self.plot_fun(stdevs, 'estimated stdev', f'stdev_{self._i:06}')
        # self.plot_fun(delta, 'delta', f'mean_{self._i:06}')
        # self.plot_fun(term1, 'exploitation', f'exploit_{self._i:06}')
        # self.plot_fun(term2, 'exploration', f'explore_{self._i:06}')
        # self._i += 1
        for i in range(self.lambdas_per_gpr):
            best_inds = np.where(acq_fun == acq_fun.max())[0]
            best_ind = np.random.choice(best_inds)
            if initialization:
                return best_ind
            else:
                lambdas = self._possible_lambdas.pop(best_ind)
                self.lambdas.append(lambdas)
                self._ran_lambdas.append(lambdas)
            acq_fun = np.delete(acq_fun, best_ind)

    def plot_fun(self, fun, fun_name, plot_name):
        ''' 
            Plot a heatmap of TimestepOptimizer's results. This is currently 
            only implemented for systems having 2 fields. 

            :param str plot_name: The file name for the plot.
        '''

        # Convert results to numpy arrays.

        lambdas = np.asarray(self._possible_lambdas)
        lambdas_total = np.asarray(self._generate_possible_lambdas())
        lam_arr = np.unique(np.sort(lambdas_total.flatten()))
        lam1s, lam2s = np.array(np.meshgrid(*[lam_arr] * self.nfields))
        fun_grid = np.zeros(lam1s.shape)
        
        # Match each performance and outcome to the lambda grid.

        for k in range(fun.size):
            lam1, lam2 = lambdas[k]
            sqdist = (lam1s - lam1) ** 2 + (lam2s - lam2) ** 2
            indices = np.unravel_index(np.argmin(sqdist), sqdist.shape)
            i, j = indices
            fun_grid[i][j] = fun[k]

        # Transform each lambda value into its product with the timestep.

        timestep = 10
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
        
        # Plot the converged/equilibrated data.

        cmap = plt.cm.get_cmap('YlOrBr')
        cmap = cmap(np.linspace(0.33, 1.00, 256))
        cmap = LinearSegmentedColormap.from_list('cmap', cmap)
        cplot = ax.pcolormesh(lam1s, lam2s, fun_grid, 
                              shading=shading, cmap=cmap, 
                              vmin=np.min(fun_grid), vmax=np.max(fun_grid))
        cbar = fig.colorbar(cplot, ax=ax)
        cbar.set_label(fun_name)

        # Finish formatting the plot.

        plt.tight_layout()
        plt.savefig(f'./../{plot_name}')
        plt.close()

