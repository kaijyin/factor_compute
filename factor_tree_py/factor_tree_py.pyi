# factor_tree_py.pyi
from typing import Dict, List, overload
import numpy as np
from numpy.typing import NDArray

class InitArgs:
    """Initialization arguments for FactorTree."""

    stock_num: int
    """Number of stocks to process."""

    nstock: int
    """Deprecated alias for stock_num."""

    batch_size: int
    """Cross-sections processed by one execute call."""

    thread_num: int
    """Configured worker thread count."""

    batch_per_day: int
    """Number of batches per day."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, stock_num: int) -> None: ...

    @overload
    def __init__(
        self, stock_num: int, batch_size: int, thread_num: int = 1
    ) -> None: ...

class ParsedExpression:
    normalized_expression: str
    fields: List[str]

class FactorTree:
    """Factor calculation tree for financial time series data."""

    @overload
    def __init__(self, stock_num: int) -> None: ...

    @overload
    def __init__(self, init_args: InitArgs) -> None: ...

    @overload
    def __init__(self, expression: str, init_args: InitArgs) -> None: ...

    @staticmethod
    def parse_expression(expression: str) -> ParsedExpression: ...

    def build(self, expression: str, fields: List[str]) -> None:
        """Build one factor expression with ordered input fields."""

    def execute(
        self, input_columns: List[NDArray[np.float64]]
    ) -> NDArray[np.float64]: ...

    def to_string(self) -> str:
        """Get string representation of the calculation tree."""

    def on_day_begin(self) -> None:
        """Signal the beginning of a trading day."""

    def on_day_end(self) -> None:
        """Signal the end of a trading day."""

    def save_checkpoint(self, filename: str) -> None:
        """Save the current state to a checkpoint file."""

    def load_checkpoint(self, filename: str) -> None:
        """Load state from a checkpoint file."""

class FactorGraph:
    """Shared calculation graph for multiple factor expressions."""

    def __init__(self, init_args: InitArgs) -> None: ...

    @property
    def fields(self) -> List[str]: ...

    @property
    def factor_expressions(self) -> List[str]: ...

    def build(
        self,
        fields: List[str],
        factor_expressions: List[str],
        nicknames: Dict[str, str] = ...,
    ) -> None:
        """Build factors, sharing common expressions and nicknames."""

    def execute(
        self, input_columns: List[NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        """Return an array shaped (factor_count, batch_size * stock_num)."""

    def on_day_begin(self) -> None:
        """Signal the beginning of a trading day."""

    def on_day_end(self) -> None:
        """Signal the end of a trading day."""

    def save_checkpoint(self, filename: str) -> None:
        """Save the current state to a checkpoint file."""

    def load_checkpoint(self, filename: str) -> None:
        """Load state from a checkpoint file."""
