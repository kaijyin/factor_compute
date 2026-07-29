import numpy as np

import factor_tree_py as factor_compute


args = factor_compute.InitArgs(5, 1)
config = factor_compute.ExecutorConfig()
config.init_args = args
graph = factor_compute.BuildFactorGraph(
    fields=["open"],
    factor_expressions=["ts_mean(open, 5)"],
)
executor = factor_compute.CreateExecutor(graph, config)
input_column = np.full(5, 100.0)
result = np.empty(5)
executor.SetInput([input_column])
executor.SetOutput([result])
executor.Execute()
print(result)
