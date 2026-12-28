"""Opt-in staging graph execution. No registered source edits."""
from threading import RLock
from unittest.mock import patch
import pandas as pd
import tensorflow as tf
import combined_original_dl as original
import original_dl_inference as inference
from app_integration_adapter import AppIntegrationAdapter

_LOCK = RLock()

class GraphModel:
    def __init__(self, model):
        self.model = model
        @tf.function(reduce_retracing=True, autograph=False, jit_compile=False)
        def call(inputs):
            return model(inputs, training=False)
        self.graph = call

    def __call__(self, inputs, training=False):
        if training is not False:
            raise RuntimeError('Training prohibited')
        return self.graph({k: tf.convert_to_tensor(v) for k,v in inputs.items()})

class StagingGraphAdapter:
    def __init__(self, root=None):
        self.adapter = AppIntegrationAdapter(root)
        self.cache = {}
        self.original_predict = inference.predict_target

    def predict(self, model, sequence, target):
        key = (id(model), target)
        if key not in self.cache:
            self.cache[key] = GraphModel(model)
        return self.original_predict(self.cache[key], sequence, target)

    def analyze_history(self, history, decision_time, *, graph=True):
        stamp = pd.Timestamp(decision_time)
        if stamp.tzinfo is None or stamp >= pd.Timestamp(self.adapter.registration['start']):
            raise ValueError('Only timezone-aware pre-registration inputs allowed')
        with _LOCK:
            if original.predict_target is not self.original_predict:
                raise RuntimeError('Unexpected prediction function')
            if not graph:
                return self.adapter.analyze_history(history, stamp)
            with patch.object(original, 'predict_target', self.predict):
                return self.adapter.analyze_history(history, stamp)

    def traces(self):
        with _LOCK:
            return {str(k): v.graph.experimental_get_tracing_count() for k,v in self.cache.items()}
