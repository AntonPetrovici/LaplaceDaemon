# 🧠 LaplaceDaemon

**LaplaceDaemon** is a zero-budget experimental trading system that combines quantitative models and multi-agent AI reasoning to generate trading signals and execute decisions in paper trading environments.

It operates as a continuously running daemon that processes market data, generates signals, and learns optimal weighting between different decision sources.

---
![LaplaceDaemon Scheme](src\Gemini_Generated_Image_3ez53n3ez53n3ez5.png)
---


# ⚙️ Core Concept

The system is built on a hybrid decision architecture:

## 📊 1. Quantitative Models
Statistical trading signals based on market data.

Examples:
- Moving Averages
- RSI (Relative Strength Index)
- Momentum Indicators
- Volatility Breakout Models

---

## 🤖 2. AI Trading Agents
Multi-agent reasoning layer (LLM-based) that interprets market context.

Agents:
- Sentiment Agent (news & sentiment)
- Risk Agent (volatility & drawdown awareness)
- Bull Agent (positive scenarios)
- Bear Agent (negative scenarios)

👉 Agents do NOT trade — they generate structured signals.

---

## 🧠 3. Neural Weighting Layer (Core Idea)

The system learns how to combine signals:

```text
final_score =
    w1 * quant_signal +
    w2 * agent_signal +
    w3 * risk_signal
````

These weights are optimized using:

* backtesting results
* PnL
* Sharpe ratio
* drawdown

👉 Goal: adaptive signal fusion instead of fixed rules.

---

## 🎯 4. Decision Engine

Converts `final_score` into actions:

* BUY
* SELL
* HOLD

---

## 💹 5. Execution Layer

Orders are executed via paper trading broker API.

---

# 📡 Market Data

* Alpaca Markets (Paper Trading + Market Data)

Provides:

* real-time stock prices
* historical OHLCV
* portfolio tracking
* simulated execution

---

# 🧰 Tech Stack

## Core

* Python 3.10+
* asyncio

## Data / Quant

* pandas
* numpy
* scipy
* ta
* vectorbt (optional backtesting)

## AI Agents

* OpenAI / Anthropic APIs (optional)
* Ollama (local models, zero-cost alternative)

## Optimization

* optuna (Bayesian optimization)
* custom evolutionary search

## Infrastructure

* FastAPI (API layer)
* SQLite (default storage)

## Visualization

* streamlit (optional dashboard)
* matplotlib

---

# 🏗 System Architecture

```text
Market Data (Alpaca)
        ↓
Feature Engineering
        ↓
┌──────────────────────┐
│ Quant Models         │
│ AI Agents           │
└──────────┬───────────┘
           ↓
Neural Weighting Layer
           ↓
Decision Engine
           ↓
Paper Trading Execution
           ↓
SQLite Portfolio Tracking
```

---

# 🔁 Execution Loop

```python
while True:

    data = fetch_market_data()

    quant_signal = run_quant_models(data)
    agent_signal = run_ai_agents(data)

    final_score = decision_engine(
        quant_signal,
        agent_signal,
        risk_signal
    )

    if final_score > threshold:
        execute_trade()

    log_state()

    sleep(60)
```

---

# 📊 Performance Tracking

Stored locally in SQLite (`/data/laplace.db`):

### Portfolio Metrics

* equity curve
* cash balance
* positions
* unrealized PnL

### Strategy Metrics

* win rate
* Sharpe ratio
* max drawdown
* total return

---

# 💰 Budget Constraint

Designed for **zero-cost operation**:

* Alpaca Paper Trading (free)
* Local LLMs (Ollama)
* Open-source quant libraries
* SQLite database
* Optional free VPS

---

# 🚀 Roadmap

## Phase 1 — Core Engine

* Market data ingestion
* Basic quant signals
* Paper trading execution

## Phase 2 — AI Agents

* sentiment / risk / reasoning agents
* structured outputs

## Phase 3 — Decision System

* weighted scoring engine
* rule-based execution

## Phase 4 — Optimization Layer

* Optuna parameter search
* backtest evaluation

## Phase 5 — Neural Weight Learning

* adaptive signal weighting
* learned strategy fusion

---

# ⚠️ Disclaimer

This project is for:

* research
* education
* experimentation

Not financial advice. No guaranteed returns.

---

# 🧠 Vision

LaplaceDaemon explores financial decision-making as a hybrid system of:

* deterministic quant signals
* probabilistic AI reasoning
* learned optimization of decision weights

aiming to approximate structured decision-making under market uncertainty.

