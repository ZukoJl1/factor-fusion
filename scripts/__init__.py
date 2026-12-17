"""七种融合方法和两套独立预处理，保留优化版公开接口。"""

from .preprocessing import pre_treat
from .linear_fusion import (
    equal_weight, ICIR_weight, max_ICIR_weight, factor_return_weight, max_IC_weight,
)
from .pca_fusion import PCA_weight
from .random_forest import rf_pre_treat, random_forest_fusion

__all__ = [
    "pre_treat", "rf_pre_treat", "equal_weight", "ICIR_weight", "max_ICIR_weight",
    "factor_return_weight", "max_IC_weight", "PCA_weight", "random_forest_fusion",
]
