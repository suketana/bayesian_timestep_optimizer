import json
import numpy as np

from openfts.timestep_optimizer.search_method import SearchMethod

class ManualSearch(SearchMethod):
    ''' 
        ManualSearch is a search method used by TimestepOptimizer. ManualSearch
        evaluates the performances and outcomes of lambdas specified by an
        input file.

        The keyword arguments for ManualSearch are given below.
        
        :param list/ndarray lambdas: A python list or 2D numpy array specifying the lambdas to evaluate.
    '''
    def __init__(self, kwargs, nfields):
        super().__init__(kwargs, nfields)
        self._required_args = {"lambdas":"['list', 'ndarray']"}
        self._validate_kwargs()
        if isinstance(kwargs['lambdas'], np.ndarray):
            kwargs['lambdas'] = kwargs['lambdas'].tolist()
        self.lambdas = kwargs['lambdas']
        self.name = 'ManualSearch'

