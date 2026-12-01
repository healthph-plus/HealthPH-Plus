"""Expected failures from fitting a forecasting model."""


class ModelFitError(RuntimeError):
    """An expected numerical failure with a diagnostic safe to return to callers."""


class RequestedModelFitError(RuntimeError):
    """The explicitly requested Prophet forecast could not be produced."""

    def __init__(self, disease_label, stage):
        self.disease_label = disease_label
        self.stage = stage
        super().__init__(f"Prophet could not fit {disease_label} during {stage}.")
