"""Appended to the native BrainNetwork_v7_ablation module in each copied project."""


class SharedProjection:
    """One paper projection for all subjects, identical to the single spatial ablation."""

    def __init__(self, **kwargs):
        kwargs["n_subjects"] = 1
        super().__init__(**kwargs)

    def forward(self, x, subject_ids=None):
        return super().forward(x, subject_ids=None)


class NoSpatialMultiscale(SharedProjection, BrainMagic_NoShortConv):
    pass


class NoSpatialBrainMagick(SharedProjection, BrainMagic_NoFeatureEncoder):
    pass


class NoMultiscaleBrainMagick(BrainMagic_NoShortConv):
    def __init__(self, **kwargs):
        # Zero encoder blocks consume no initialisation draws. The identity sends
        # the existing D-channel projection directly to the native D-wide head.
        kwargs["num_blocks1"] = 0
        super().__init__(**kwargs)
        self.feature_encoder = nn.Identity()


class NoSpatialMultiscaleBrainMagick(SharedProjection, NoMultiscaleBrainMagick):
    pass
