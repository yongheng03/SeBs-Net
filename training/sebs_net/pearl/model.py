"""Retain the existing backbone and forecast head; replace interaction only."""
from source_model import WaterStateLite as SourceModel, CONFIG
from interaction_variants import InteractionReplacement


class WaterStateLite(SourceModel):
    def __init__(self, stations, initial=None):
        super().__init__(stations, initial)
        self.process.interaction = InteractionReplacement(
            self.process.interaction, CONFIG['interaction_variant'], CONFIG['seed'])

    def active_parameter_count(self):
        excluded = self.process.mapping.inactive_prefixes('process.mapping.')
        if CONFIG['interaction_variant'] != 'rsli_rezero':
            excluded += ['process.descriptors.interaction_projection.']
        return sum(p.numel() for name, p in self.named_parameters()
                   if not any(name.startswith(k) for k in excluded))
