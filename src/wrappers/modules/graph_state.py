"""Checkpoint the periodic feature graph actually used by input wrappers."""


class FeatureGraphState:
    def get_extra_state(self):
        model = self.inner_backbone()
        graphs = {}
        for name in model.feature_graph_attributes:
            value = getattr(model, name, None)
            if value is not None:
                graphs[name] = (tuple(t.detach().cpu() for t in value) if isinstance(value, tuple)
                                else value.detach().cpu())
        return {'epoch': self._epoch, 'steps': getattr(self, 'steps', 0), 'graphs': graphs}

    def set_extra_state(self, state):
        self._loaded_feature_graph = bool(state and state['graphs'])
        if state is None:
            return
        self._epoch = int(state['epoch'])
        if hasattr(self, 'steps'):
            self.steps = int(state.get('steps', 0))
        model = self.inner_backbone()
        for name, value in state['graphs'].items():
            if name not in model.feature_graph_attributes:
                raise ValueError(f'Unexpected feature graph {name!r} in checkpoint')
            placed = (tuple(t.to(model.device) for t in value) if isinstance(value, tuple)
                      else model.sparse_adj_to_device(value) if value.is_sparse else value.to(model.device))
            setattr(model, name, placed)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Legacy checkpoints saved weights but not the last refreshed graph.
        state_dict.setdefault(prefix + '_extra_state', None)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
