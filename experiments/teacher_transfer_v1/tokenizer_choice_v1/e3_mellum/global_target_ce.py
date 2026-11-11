"""Target-weighted CE with independently normalized auxiliary loss."""


def global_target_loss(nll, aux, valid_micro, valid_update, accumulation, aux_coef):
    return nll * (valid_micro / valid_update) + aux_coef * aux / accumulation
