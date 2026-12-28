"""Read-only mapping of verified context and frozen research decision."""
from copy import deepcopy
import json
import pandas as pd

def map_card(context, result, registration):
    d = pd.Timestamp(context['decision_time'])
    r = pd.Timestamp(result['decision_time'])
    start = pd.Timestamp(registration['start'])
    if any(x.tzinfo is None for x in (d,r,start)) or d != r or d >= start:
        raise ValueError('Timestamp mismatch or sealed boundary')
    if context['checks'] != 23 or context['source'] != 'VALIDATED_COMPLETED_CANDLES' or context['display_only'] is not True:
        raise ValueError('Unvalidated context')
    for k in ('trade_authorized','production_ready','prospective_evaluation'):
        if context.get(k) is not False: raise ValueError(k)
    for k in ('trade_authorized','production_ready','automatic_trading','additional_no_trade_filter','dl_direction_override','new_training'):
        if result.get(k) is not False: raise ValueError(k)
    if result['official_decision'] is not None or result['official_trade_setup'] is not None or result['diagnostic_only'] is not True:
        raise ValueError('Research authority violated')
    if result['symbol'] != 'BTCUSD' or result['policy_variant'] != 'FROZEN_RESEARCH_CHALLENGER': raise ValueError('Wrong symbol or policy')
    direction = result['decision']; setup = result['trade_setup']
    if direction not in ('BUY','SELL','NO_TRADE'): raise ValueError('Analysis unavailable; do not render a decision')
    active = direction != 'NO_TRADE'
    if result['strategy_authority'] is not True or result['strategy_direction'] != direction or result['original_opportunity'] is not active:
        raise ValueError('Strategy authority mismatch')
    if (setup is not None) != active or (active and setup['direction'] != direction): raise ValueError('Setup mismatch')
    c = context['market_context']
    for tf in ('15M','1H','4H'):
        if pd.Timestamp(c[tf]['source_close_time']) != (d.floor('4h') if tf=='4H' else d): raise ValueError('Context endpoint mismatch')
    if c['reference_price'] != c['15M']['close']: raise ValueError('Reference price mismatch')
    confidence = result['confidence']
    if confidence is not None and (not 0 <= confidence['score'] <= 100 or confidence.get('trade_success_probability') is not False or confidence.get('used_as_trade_filter') is not False): raise ValueError('Confidence contract')
    card = dict(symbol='BTCUSD', decision_time=d.isoformat(), market_structure=dict(trend=context['market_trend'], structure=context['market_structure'], bias={tf:c[tf]['bias'] for tf in ('15M','1H','4H')}, support=c['1H']['support'], resistance=c['1H']['resistance'], reference_price=c['reference_price'], indicators=deepcopy(c)), decision=direction, reason=result['reason'], strategy_direction=result['strategy_direction'], ml_direction=result['ml_direction'], relationship=result['relationship'], confidence=deepcopy(confidence), trade_setup=deepcopy(setup), diagnostic_only=True, trade_authorized=False, production_ready=False, automatic_trading=False, profitability_verified=False, official_decision=None, official_trade_setup=None, prospective_evaluation=False)
    json.dumps(card,allow_nan=False)
    return card
