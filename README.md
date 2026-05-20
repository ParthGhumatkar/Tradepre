# TradePre — ML-Powered Trading Prediction System

Predicts whether price will hit R1 (bullish) or S1 (bearish) first on the next trading day for Indian stocks using an ensemble of ML models + Claude synthesis.

## Project Structure

```
tradepre/
├── config.py              # API keys, stock config, model params
├── data_collector.py      # Fetch OHLCV from Kite Connect
├── feature_engineer.py    # Technical indicators & derived features
├── label_creator.py       # R1-before-S1 labeling logic
├── model_trainer.py       # Train XGBoost, Random Forest, LogReg
├── backtester.py          # Walk-forward validation
├── predictor.py           # Daily prediction from trained models
├── claude_synthesizer.py  # Claude LLM synthesis layer
├── run_daily.py           # Main daily pipeline (8 AM runner)
├── utils.py               # Shared helpers
├── data/                  # Raw & processed CSVs
├── models/                # Saved trained models
├── logs/                  # Daily prediction logs
└── outputs/               # Reports and analysis
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Edit `config.py` with your:
   - Kite Connect API key and access token
   - Anthropic API key
   - Stock symbol (default: AVALON)

3. Collect data:
   ```bash
   python data_collector.py
   ```

4. Build features + labels:
   ```bash
   python feature_engineer.py
   python label_creator.py
   ```

5. Train models:
   ```bash
   python model_trainer.py
   ```

6. Backtest:
   ```bash
   python backtester.py
   ```

7. Run daily prediction:
   ```bash
   python run_daily.py
   ```

## Desktop app (Flet)

After installing dependencies, launch the TradePre desktop UI:

```bash
python app.py
```

This opens **TradePre · AVALON** with setup/train actions and a live 5-minute signals workspace.

## Workflow

**Phase 1 (Week 1-2):** Collect data, engineer features, create labels
**Phase 2 (Week 3):** Train XGBoost, validate with walk-forward
**Phase 3 (Week 4):** Add ensemble (RF + LogReg), integrate Claude synthesis
**Phase 4 (Ongoing):** Paper trade, refine features, track accuracy
