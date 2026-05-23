# 🧠 LaplaceDaemon

**LaplaceDaemon** is a zero-budget experimental trading system that combines quantitative models and multi-agent AI reasoning to generate trading signals and execute decisions in simulated or paper trading environments.

The system is designed as a continuously running daemon that analyzes market data, produces structured signals, and uses a learned weighting system (neural optimization layer) to determine final trading actions.

---

# ⚙️ Core Idea

The system is built on a hybrid decision architecture:

### 1. Quantitative Models
Traditional statistical and mathematical models generate structured market signals.

Examples:
- Moving Averages
- RSI (Relative Strength Index)
- Volatility Breakout Models
- Momentum Indicators

---

### 2. AI Trading Agents
Multi-agent system (LLM-based) that provides contextual reasoning.

Agents include:
- 📊 Sentiment Agent (news / market sentiment)
- 🧠 Risk Agent (drawdown / volatility evaluation)
- 🐂 Bull Agent (positive scenario analysis)
- 🐻 Bear Agent (negative scenario analysis)

Agents do NOT trade directly — they produce structured reasoning signals.

---

### 3. Neural Weighting Layer (Core Innovation)

A neural optimization layer learns how to combine signals from:

- Quantitative models
- AI agents

Instead of hard rules, the system learns optimal weights:
final_score =
w1 * quant_signal +
w2 * agent_signal +
w3 * risk_signal

These weights are optimized using:
- backtesting results
- performance metrics (PnL, Sharpe ratio, drawdown)

Over time, the system adapts and improves signal interpretation.

---

### 4. Decision Engine

The decision engine converts final scores into actions:

- BUY
- SELL
- HOLD

Based on dynamic thresholds learned from optimization.

---

### 5. Execution Layer

Orders are executed via paper trading broker API.

---

# 📡 Market Data Sources

The system uses free-tier APIs only:

### Primary Broker + Data Provider:
- 🟢 Alpaca Markets (Paper Trading)
https://alpaca.markets


Provides:
- real-time stock prices
- historical OHLCV data
- paper trading execution
- portfolio tracking

---

# 🧰 Tech Stack

## Core Language
- Python 3.10+

---

## Data & Analysis
- pandas
- numpy

---

## Quant Models
- ta (technical analysis library)
- scipy (statistics)
- vectorbt (optional backtesting engine)

---

## AI Agents
- OpenAI / Anthropic APIs (optional)
- OR local models via Ollama (free alternative)

Optional local AI stack:
- llama.cpp
- ollama

---

## Optimization Layer
- optuna (Bayesian optimization)
- numpy (custom evolution strategies)

---

## Backend / Infrastructure
- FastAPI (API layer)
- asyncio (async execution engine)

---

## Storage
- SQLite (default, zero-budget)
- optional: PostgreSQL (future scaling)

---

## Visualization (optional)
- streamlit (dashboard)
- matplotlib (charts)

---

# 🧠 System Architecture

Market Data (Alpaca)
↓
Feature Engineering Layer
↓
┌──────────────────────────────┐
│ Quant Models │
│ AI Agents │
└──────────────┬───────────────┘
↓
Neural Weighting Layer
(Optimized Parameters)
↓
Decision Engine
↓
Paper Trading Execution
↓
Portfolio Tracking DB


---

# 📊 Performance Tracking

The system logs:

### Portfolio metrics:
- total equity
- cash balance
- open positions
- unrealized PnL

### Strategy metrics:
- win rate
- Sharpe ratio
- max drawdown
- return over time

Stored in:
- SQLite database (`/data/laplace.db`)

---

# 🔁 Execution Loop

The daemon runs continuously:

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

💰 Budget Constraint

This project is designed for zero-cost operation:

Free components:
Alpaca Paper Trading API (free tier)
Local AI models (Ollama)
Open-source quant libraries
SQLite database
Free VPS (optional future upgrade)

No paid infrastructure is required at MVP stage.

🚀 Development Roadmap
Phase 1 — Core Engine
Alpaca connection
data ingestion
basic quant signals
Phase 2 — AI Agents
sentiment agent
risk agent
structured output format
Phase 3 — Decision System
weighted scoring model
rule-based execution
Phase 4 — Optimization Layer
Optuna tuning
parameter search
performance evaluation
Phase 5 — Neural Weight Learning
learned weighting of signals
adaptive strategy selection
⚠️ Disclaimer

This project is for:

research
education
experimentation

It is NOT financial advice and does not guarantee profits.

🧠 Vision

LaplaceDaemon is an attempt to model financial decision-making as a hybrid system of:

deterministic quant signals
probabilistic AI reasoning
learned weighting optimization

with the goal of approximating structured decision-making under market uncertainty.


