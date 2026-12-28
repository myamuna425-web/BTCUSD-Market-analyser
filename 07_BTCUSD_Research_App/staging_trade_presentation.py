"""Display-only trade management for mapped historical research cards."""
from copy import deepcopy
from math import isfinite, isclose
from datetime import datetime

def present_trade(card):
    if any(card.get(k) is not False for k in ('trade_authorized','production_ready','automatic_trading','prospective_evaluation')) or card.get('diagnostic_only') is not True or card.get('official_decision') is not None or card.get('official_trade_setup') is not None:
        raise ValueError('Research authority violated')
    direction=card['decision']; s=card['trade_setup']
    out=dict(decision=direction, decision_time=card['decision_time'], confidence=deepcopy(card['confidence']), management=None, warnings=[], diagnostic_only=True, trade_authorized=False, production_ready=False)
    if direction=='NO_TRADE':
        if s is not None: raise ValueError('Unexpected setup')
        return out
    if direction not in ('BUY','SELL') or not s or s['direction']!=direction or s.get('trade_authorized') is not False: raise ValueError('Invalid setup')
    e,sl,tp,r,rew,orig=(float(s[k]) for k in ('entry','stop_loss','target','risk_points','reward_points','original_risk_points'))
    sign=1 if direction=='BUY' else -1
    if not all(isfinite(x) and x>0 for x in (e,sl,tp,r,rew,orig)) or not isclose(sign*(e-sl),r,abs_tol=1e-8) or not isclose(sign*(tp-e),rew,abs_tol=1e-8) or r>orig+1e-8 or s['invalidation']!=s['stop_loss'] or not isclose(s['gross_risk_reward'],rew/r,abs_tol=1e-8): raise ValueError('Invalid trade geometry')
    d,expiry,deadline=(datetime.fromisoformat(x) for x in (card['decision_time'],s['entry_expiry'],s['common_execution_deadline']))
    bars=s['entry_validity_bars']
    if not all(x.tzinfo for x in (d,expiry,deadline)) or bars not in (1,2,4) or (expiry-d).total_seconds()!=900*bars or (deadline-d).total_seconds()!=43200: raise ValueError('Invalid validity')
    c=s['cover']
    if c['cover_activated'] or c['actual_fill_available'] or c['effective_stop']!=sl: raise ValueError('Unexpected execution state')
    if c['enabled']:
        t,p=c['trigger_price'],c['protected_stop']
        if not c['protection_valid'] or not all(isfinite(x) and x>0 for x in (t,p)) or not (sign*(t-e)>0 and sign*(tp-t)>0 and sign*(t-p)>0 and sign*(p-sl)>0) or not c['requires_completed_candle'] or not c['effective_from_next_bar']: raise ValueError('Invalid cover geometry')
    if rew<300: out['warnings'].append('TARGET_BELOW_300')
    if rew/r<1: out['warnings'].append('RISK_EXCEEDS_REWARD')
    if s['predicted_net_points']<0: out['warnings'].append('NEGATIVE_PREDICTED_NET')
    out['management']=dict(setup=deepcopy(s),risk_reduction_percent=100*(orig-r)/orig,cover_label='PLANNED_NOT_ACTIVATED' if c['enabled'] else 'DISABLED',entry_status='HISTORICAL_NOT_ACTIVE',tp2=None)
    return out
