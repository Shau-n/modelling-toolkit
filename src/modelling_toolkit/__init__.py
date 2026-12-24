"""Fast, cached statistical modelling with sensible defaults."""

from modelling_toolkit.core.cache import cache_info, clear_cache
from modelling_toolkit.core.dataset import Dataset, Roles
from modelling_toolkit.core.settings import settings
from modelling_toolkit.data.clean import CleanData
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.split import SplitData

__all__ = [
    "CleanData",
    "Dataset",
    "LoadData",
    "Roles",
    "SplitData",
    "cache_info",
    "clear_cache",
    "settings",
]
