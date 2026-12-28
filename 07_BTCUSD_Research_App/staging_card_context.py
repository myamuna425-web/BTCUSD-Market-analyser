"""Display-only market context; never changes strategy or model inputs."""
import math
import pandas as pd
from practical_market_data import validate_history
from feature_engineering import build_timeframes, build_indicators, build_market_context

def build_card_context(history, decision, registration):
    d = pd.Timestamp(decision)
    start = pd.Timestamp(registration['start'])
    if d.tzinfo is None or start.tzinfo is None or d >= start:
        raise ValueError('Only timezone-aware pre-registration decisions allowed')
    d = d.tz_convert('UTC')
    validated = validate_history(history, d)
    candles = build_timeframes(history.copy(deep=True), d)
    indicators = {tf: build_indicators(frame) for tf, frame in candles.items()}
    context = build_market_context(indicators)
    for tf, frame in candles.items():
        c = context[tf]
        if pd.Timestamp(c['source_close_time']) != pd.Timestamp(frame.close_time.iloc[-1]):
            raise ValueError('Context endpoint mismatch')
        c['source_close_time'] = pd.Timestamp(c['source_close_time']).isoformat()
        close = frame['close']
        c['ema20'] = float(close.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1])
        c['ema50'] = float(close.ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1])
        c['sma200'] = float(close.rolling(200, min_periods=200).mean().iloc[-1])
        c['bias'] = ('BULLISH' if c['close'] > c['ema20'] > c['ema50'] else 'BEARISH' if c['close'] < c['ema20'] < c['ema50'] else 'MIXED')
        c['volume_status'] = ('UNAVAILABLE' if c['volume_ratio'] is None else 'ABOVE_AVERAGE' if c['volume_ratio'] > 1.2 else 'BELOW_AVERAGE' if c['volume_ratio'] < .8 else 'NORMAL')
        c['structure'] = ('UNAVAILABLE' if c['support'] is None or c['resistance'] is None else 'ABOVE_PRIOR_RANGE' if c['close'] > c['resistance'] else 'BELOW_PRIOR_RANGE' if c['close'] < c['support'] else 'WITHIN_PRIOR_RANGE')
        for key, value in c.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f'Nonfinite {tf} {key}')
    return dict(decision_time=d.isoformat(), source='VALIDATED_COMPLETED_CANDLES', checks=validated['checks'], market_trend=context['4H']['bias'], market_structure=context['1H']['structure'], market_context=context, display_only=True, trade_authorized=False, production_ready=False, prospective_evaluation=False)
