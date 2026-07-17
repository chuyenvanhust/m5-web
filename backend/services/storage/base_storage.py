from abc import ABC, abstractmethod
import pandas as pd

class BaseStorage(ABC):
    @abstractmethod
    def connect(self) -> None:
        pass
    @abstractmethod
    def close(self) -> None:
        pass
    @abstractmethod
    def get_series(self, item_id: str, store_id: str) -> pd.DataFrame:
        pass
    @abstractmethod
    def get_aggregated_sales(self, store_id: str) -> pd.DataFrame:
        pass