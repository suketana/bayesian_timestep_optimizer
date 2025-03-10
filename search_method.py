class SearchMethod():
    ''' 
        SearchMethod is a parent class of TimestepOptimizer's search classes,
        which include BayesOptSearch, GridSearch, and ManualSearch.

        :param dict kwargs: Keywords arguments specific to a search class.
        :param int nfields: The number of fields in the OpenFTS object to search through.
    '''
    def __init__(self, kwargs, nfields):
        self.kwargs = kwargs
        self.lambdas = []
        self.nfields = nfields

    def get_next_lambdas(self, timestep_optimizer):
        ''' 
            Get the next lambdas to evaluate. 

            :param  timestep_optimizer: The TimestepOptimizer object running the search method.
        '''
        return self.lambdas.pop(0)

    def get_nevaluations(self):
        ''' Get the number of lambdas left to evaluate. '''
        return len(self.lambdas)

    def remove_lambdas(self, timestep_optimizer):
        ''' 
            Remove lambdas from the search space.

            :param  timestep_optimizer: The TimestepOptimizer object running the search method.
        '''
        lambdas_evaluated = timestep_optimizer.lambdas_evaluated
        self.lambdas = [x for x in self.lambdas if x not in lambdas_evaluated]

    def _validate_kwargs(self):
        ''' Validate the keyword arguments for the search method. '''
        for required_key, required_types in self._required_args.items():
            assert(required_key in self.kwargs), f"{required_key} not found in keyword arguments"
            assert(type(self.kwargs[required_key]).__name__ in required_types), f"keyword argument '{required_key}' = '{self.kwargs[required_key]}' has type {type(self.kwargs[required_key]).__name__}, but type must be '{required_types}'"

