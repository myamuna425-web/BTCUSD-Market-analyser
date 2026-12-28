"""Research-only adapter. Does not modify registered sources or models."""
from pathlib import Path
import json
import pandas as pd

class AppIntegrationAdapter:
    def __init__(self, root=None):
        self.root = Path(root or Path(__file__).resolve().parent).resolve()
        from prospective_replay import ROOT, REG, POL, fingerprints
        import joblib
        from final_combined_engine import FinalCombinedEngine
        if self.root != ROOT.resolve():
            raise RuntimeError('Adapter must reside in registered project root')
        self.registration = json.loads(REG.read_text())
        self.fingerprints = fingerprints
        self.verify()
        self.calibrator = joblib.load(POL / 'Corrected_Entry_Calibrator.joblib')
        if list(self.calibrator.classes_) != [False, True]:
            raise RuntimeError('Unexpected calibrator classes')
        self.engine = FinalCombinedEngine(self.root, trusted_local_models=True)

    def verify(self):
        current, _ = self.fingerprints()
        if current != self.registration['fingerprints']:
            raise RuntimeError('Registered fingerprints changed')

    def analyze_history(self, history, decision_time):
        # Only pre-registration fixtures while the prospective test is sealed.
        stamp = pd.Timestamp(decision_time)
        if stamp.tzinfo is None:
            raise ValueError('Timezone-aware decision required')
        if stamp >= pd.Timestamp(self.registration['start']):
            raise RuntimeError('Research adapter restricted to pre-window fixtures')
        self.verify()
        before = history.copy(deep=True)
        result = self.engine.analyze(history, stamp)
        final = adapt_result(result, self.calibrator, stamp)
        pd.testing.assert_frame_equal(history, before, check_exact=True)
        self.verify()
        return final


def adapt_result(result, calibrator, stamp):
    from consolidated_decision import consolidate
    from final_combined_engine import integrate_cover, validate_final_output, json_safe
    from corrected_candidate_ranking import select
    base = result['final_analysis']
    direction = base['decision']
    validate_final_output(base)
    if direction in ('NO_TRADE', 'ANALYSIS_UNAVAILABLE'):
        final = dict(base)
    else:
        original = result['original_analysis']
        combined = dict(original['combined_analysis'])
        opt = dict(combined['trade_optimization'])
        ranked = opt['ranked']
        if len(ranked) != opt['candidate_count'] or ranked.Signal_ID.nunique() != 1:
            raise RuntimeError('Candidate population mismatch')
        if not ranked.Original_Direction.eq(direction).all():
            raise RuntimeError('Direction mismatch')
        chosen = select(ranked, calibrator)
        if len(chosen) != 1:
            raise RuntimeError('Expected one candidate')
        opt['selected'] = chosen.iloc[0].to_dict()
        combined['trade_optimization'] = opt
        decision = consolidate(combined, stamp)
        final = integrate_cover({'consolidated_decision': decision, 'combined_analysis': combined})
        if final['decision'] != direction or final['confidence'] != base['confidence']:
            raise RuntimeError('Direction or confidence changed')
        final['reason'] = 'Original strategy authority preserved; frozen corrected research ranking selected setup.'
    validate_final_output(final)
    final = json_safe(final)
    final['policy_variant'] = 'FROZEN_RESEARCH_CHALLENGER'
    final['official_decision'] = None
    final['official_trade_setup'] = None
    final['diagnostic_only'] = True
    json.dumps(final, allow_nan=False)
    return final


def self_test():
    from combined_original_dl import corrected_history
    adapter = AppIntegrationAdapter()
    for direction in ('BUY', 'SELL'):
        history, stamp = corrected_history(direction)
        final = adapter.analyze_history(history, stamp)
        if final['decision'] != direction or final['official_decision'] is not None:
            raise RuntimeError('Fixture failed: ' + direction)
        print(json.dumps(final, indent=2, allow_nan=False))
    for direction in ('NO_TRADE', 'ANALYSIS_UNAVAILABLE'):
        fixture = {'final_analysis': dict(decision=direction, trade_setup=None,
                   trade_authorized=False, production_ready=False, automatic_trading=False)}
        final = adapt_result(fixture, adapter.calibrator, None)
        if final['decision'] != direction or final['trade_setup'] is not None:
            raise RuntimeError('Inactive fixture failed')
        print(direction, 'synthetic output branch PASS')
    print('ADAPTER SELF-TEST PASS — RESEARCH ONLY')

if __name__ == '__main__':
    self_test()
