"""
Claude Synthesis Layer
Feeds all 3 model predictions + market context into Claude API.
Claude acts as the final decision maker — reconciling conflicting signals,
flagging no-trade days, and providing reasoning.

This is the "ensemble + LLM" approach from the document.
"""

import json

from openai import OpenAI

import config
from utils import setup_logger

logger = setup_logger("claude_synthesizer")

SYSTEM_PROMPT = """You are an expert Indian stock market analyst specializing in smallcap stocks and pivot-based intraday/swing trading. You receive predictions from three ML models (XGBoost, Random Forest, Logistic Regression) along with market context data.

Your job:
1. Synthesize the three model predictions into a final verdict
2. Explain WHY you agree or disagree with the models
3. Flag conflicting signals and suggest NO TRADE when uncertainty is high
4. Consider market context (VIX, volume, trend strength) in your reasoning

Critical rules:
- When all 3 models agree AND context supports it → strong signal
- When models disagree → dig into context to break the tie
- High VIX (>20) + low ADX (<20) = choppy market → lean toward NO TRADE
- RSI extremes (>75 or <25) override model predictions for mean reversion
- Volume ratio <0.5 on any signal = weak conviction → downgrade confidence
- CPR width <0.3% = narrow range day likely → pivot levels may not be reached

Respond in this exact JSON format:
{
  "final_signal": "BULLISH" | "BEARISH" | "NO_TRADE",
  "confidence": "HIGH" | "MEDIUM" | "LOW",
  "reasoning": "2-3 sentence explanation",
  "key_factors": ["factor1", "factor2", "factor3"],
  "risk_note": "One line about what could go wrong",
  "r1_target": true/false,
  "s1_target": true/false
}"""


def synthesize_prediction(prediction_result: dict) -> dict:
    """
    Send model predictions + context to Claude for final synthesis.
    Returns Claude's final verdict as a dict.
    """
    e = prediction_result["ensemble"]
    ctx = prediction_result["context"]

    user_message = f"""Here are today's ML model predictions for {prediction_result['symbol']}:

**Model Predictions:**
- XGBoost: {'BULLISH' if prediction_result['xgboost']['prediction'] else 'BEARISH'} (probability: {prediction_result['xgboost']['probability']})
- Random Forest: {'BULLISH' if prediction_result['random_forest']['prediction'] else 'BEARISH'} (probability: {prediction_result['random_forest']['probability']})
- Logistic Regression: {'BULLISH' if prediction_result['logistic']['prediction'] else 'BEARISH'} (probability: {prediction_result['logistic']['probability']})
- Ensemble Vote: {e['bullish_votes']}/3 bullish, avg probability: {e['avg_probability']}

**Market Context:**
- RSI: {ctx['rsi']}
- MACD Histogram: {ctx['macd_histogram']}
- Volume Ratio: {ctx['volume_ratio']}x average
- Gap at open: {ctx['gap_pct']}%
- EMA Alignment: {ctx['ema_alignment']}/3 (price above how many EMAs)
- ADX (trend strength): {ctx['adx']}
- Bollinger Band Position: {ctx['bb_position']} (0=lower, 1=upper)
- ATR as % of price: {ctx['atr_pct']}%
- CPR Width: {ctx['cpr_width_pct']}%
- India VIX: {ctx['vix_close']}
- Consecutive candle streak: {ctx['consecutive_candles']}
- Distance from EMA20: {ctx['dist_from_ema20_pct']}%

Question: Will price hit R1 before S1 tomorrow? Give your final synthesis."""

    try:
        client = OpenAI(api_key=config.OPENAI_API_KEY)

        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            max_tokens=500,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        raw_text = (response.choices[0].message.content or "").strip()

        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        synthesis = json.loads(raw_text)
        logger.info(
            f"Claude synthesis: {synthesis['final_signal']} "
            f"(confidence={synthesis['confidence']})"
        )
        return synthesis

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Claude response as JSON: {e}")
        logger.error(f"Raw response: {raw_text}")
        return {
            "final_signal": "NO_TRADE",
            "confidence": "LOW",
            "reasoning": f"Claude response parsing failed: {str(e)}",
            "key_factors": ["parse_error"],
            "risk_note": "System error — do not trade on this signal",
            "r1_target": False,
            "s1_target": False,
        }

    except Exception as e:
        logger.error(f"Claude API call failed: {e}")
        return {
            "final_signal": "NO_TRADE",
            "confidence": "LOW",
            "reasoning": f"API error: {str(e)}",
            "key_factors": ["api_error"],
            "risk_note": "System error — do not trade on this signal",
            "r1_target": False,
            "s1_target": False,
        }


def format_synthesis_report(synthesis: dict) -> str:
    """Format Claude's synthesis as readable text."""
    lines = [
        "",
        "CLAUDE SYNTHESIS",
        "-" * 40,
        f"Final Signal:  {synthesis['final_signal']}",
        f"Confidence:    {synthesis['confidence']}",
        f"",
        f"Reasoning:     {synthesis['reasoning']}",
        f"",
        f"Key Factors:",
    ]
    for factor in synthesis.get("key_factors", []):
        lines.append(f"  • {factor}")

    lines.extend([
        f"",
        f"Risk Note:     {synthesis.get('risk_note', 'N/A')}",
        f"R1 Target:     {'Yes' if synthesis.get('r1_target') else 'No'}",
        f"S1 Target:     {'Yes' if synthesis.get('s1_target') else 'No'}",
        "-" * 40,
    ])
    return "\n".join(lines)
