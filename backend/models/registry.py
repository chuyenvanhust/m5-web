"""
Model Registry — tự động discover tất cả models trong thư mục models/.
Không cần sửa file này khi thêm model mới.
"""
import importlib
import pkgutil
import logging
from pathlib import Path
from .base import BaseForecaster

logger = logging.getLogger(__name__)

_registry: dict[str, type[BaseForecaster]] = {}
_discovered = False


def _autodiscover():
    global _discovered
    if _discovered:
        return

    models_dir = Path(__file__).parent
    for _, module_name, _ in pkgutil.iter_modules([str(models_dir)]):
        # Chỉ load file tên dạng *_model.py
        if not module_name.endswith("_model"):
            continue
        try:
            module = importlib.import_module(
                f".{module_name}", package=__package__
            )
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BaseForecaster)
                    and attr is not BaseForecaster
                    and attr.MODEL_ID  # bỏ qua class chưa set MODEL_ID
                ):
                    _registry[attr.MODEL_ID] = attr
                    logger.info(f"Registered model: {attr.MODEL_ID} ({attr.MODEL_NAME})")
        except Exception as e:
            logger.error(f"Lỗi khi load model module '{module_name}': {e}")

    _discovered = True


def get_registry() -> dict[str, type[BaseForecaster]]:
    _autodiscover()
    return _registry


def get_model_class(model_id: str) -> type[BaseForecaster]:
    registry = get_registry()
    if model_id not in registry:
        raise ValueError(
            f"Model '{model_id}' không tồn tại. "
            f"Available: {list(registry.keys())}"
        )
    return registry[model_id]


def get_model(model_id: str) -> BaseForecaster:
    """Tạo instance mới của model theo model_id."""
    return get_model_class(model_id)()


def list_models() -> list[dict]:
    """Trả về danh sách model info để API trả về cho UI."""
    _autodiscover()
    return [
        {
            "id":          cls.MODEL_ID,
            "name":        cls.MODEL_NAME,
            "description": cls.DESCRIPTION,
            "params":      cls.DEFAULT_PARAMS,
        }
        for cls in _registry.values()
    ]
