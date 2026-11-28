"""Keep upstream action/cutoff semantics; charge after fingerprint creation."""
import numpy as np

from aizynthfinder.context.policy.expansion_strategies import TemplateBasedExpansionStrategy
from aizynthfinder.context.policy.utils import _make_fingerprint


class BudgetedTemplateStrategy(TemplateBasedExpansionStrategy):
    def __init__(self, key, config, budget, **kwargs):
        self.budget = budget
        super().__init__(key, config, **kwargs)

    def _predict(self, mol, model):
        fp_arr = _make_fingerprint(mol, model)
        self.budget.charge()
        return np.array(model.predict(fp_arr)).flatten()
