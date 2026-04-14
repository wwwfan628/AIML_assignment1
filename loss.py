import torch
import torch.nn as nn

from evaluator import evaluate_formula, LogProbSemiring
from pysdd.sdd import SddManager
EPSILON = 1e-9

def exactly_one(n):    # n is the number of Boolean variables
    """
    Returns an SDD formula enforcing exactly one variable is True
    over n Boolean variables.
    """

    manager = SddManager(var_count=n)

    # Variables: x1 ... xn
    vars = [manager.literal(i + 1) for i in range(n)]

    # At least one
    at_least_one = vars[0]
    for v in vars[1:]:
        at_least_one = at_least_one | v

    # At most one
    at_most_one = manager.true()
    for i in range(n):
        for j in range(i + 1, n):
            at_most_one = at_most_one & (~vars[i] | ~vars[j])

    # Combine
    exactly_one = at_least_one & at_most_one

    return manager, exactly_one



class SemanticLoss(nn.Module):
    def __init__(self, sdd_formula):
        super().__init__()
        self.sdd_formula = sdd_formula
        self.semiring = LogProbSemiring()

    def forward(self, logits):
        probs = torch.sigmoid(logits).clamp(EPSILON, 1.0 - EPSILON)
        batch_losses = []

        for i in range(probs.shape[0]):
            log_prob_valid = evaluate_formula(
                self.sdd_formula,
                probs[i],
                self.semiring
            )
            batch_losses.append(-log_prob_valid)

        return torch.stack(batch_losses).mean()