import numpy as np
from math import log10

from openfts.timestep_optimizer.search_method import SearchMethod

class GridSearch(SearchMethod):
    ''' 
        GridSearch is a search method used by TimestepOptimizer. GridSearch
        evaluates the performances and outcomes of lambdas on a meshgrid.

        The keyword arguments for GridSearch are given below.
        
        :param float min_lambda: The minimum lambda to evaluate.
        :param float max_lambda: The maximum lambda to evaluate.
        :param int points_per_lambda: The number of points to evaluate between and including the minimum and maximum lambda. Higher values increase the resolution of the search but also the computational cost.
    '''
    def __init__(self, kwargs, nfields):
        super().__init__(kwargs, nfields)
        self._required_args = {"min_lambda":"[int, float]", "max_lambda":"[int, float]", "points_per_lambda":"int"}
        self._validate_kwargs()
        self.max_lambda = kwargs['max_lambda']
        self.min_lambda = kwargs['min_lambda']
        self.points_per_lambda = kwargs['points_per_lambda']
        self.name = 'GridSearch'
        self._generate_lambdas()

    def _generate_lambdas(self):
        ''' 
            Generate a list of lambdas. This list contains every permutation of
            lambdas contained within a logspaced mesh grid.
        '''
        min_power = log10(self.min_lambda)
        max_power = log10(self.max_lambda)
        lambda_list = np.logspace(min_power, max_power, 
                                  num=self.points_per_lambda).tolist()
        lambdas = np.array(np.meshgrid(*[lambda_list] * self.nfields))
        lambdas = lambdas.T.reshape(-1, self.nfields)
        self.lambdas = lambdas.tolist()

