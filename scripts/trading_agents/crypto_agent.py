import logging
from datetime import datetime, timezone
from typing import Optional

import sys

import pandas as pd

sys.path.append("F:\\Trading PipeLine\\scripts")

from binance_operator.client import BinanceClient


# Logging
logger = logging.getLogger("LaplaceDaemon.CryptoAgent")


# CONSTANTS 
SUPPORTED_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SUPPORTED_TIMEFRAMES = ["1h", "1d"]
 
# Signal thresholds for action mapping
BUY_THRESHOLD = 0.2
SELL_THRESHOLD = -0.2
 
# Funding rate thresholds for market sentiment
FUNDING_EXTREME_LONG = 0.001    # >0.1% — market overextended long
FUNDING_EXTREME_SHORT = -0.0005  # <-0.05% — market overextended short

# TRADING AGENT

class CryptoAgent:
    """
    AI signal agent for crypto perpetual futures.
 
    Uses DeepSeek (via TradingAgents framework) to reason about
    market conditions based on technical data from Binance.
 
    Only Technical Analyst + Bull/Bear Researchers + Risk Agent
    are used — Fundamentals and News agents are skipped as they
    are not relevant for crypto perpetuals.
 
    Attributes:
        client (BinanceClient): Binance market data client.
        llm_provider (str): LLM provider name (default: "deepseek").
        model (str): Model name (default: "deepseek-chat").
    """
 
    def __init__(
        self,
        client: BinanceClient,
        llm_provider: str = "deepseek",
        model: str = "deepseek-chat",
        max_debate_rounds: int = 1,
    ) -> None:
        """
        Initialize the CryptoAgent.
 
        Args:
            client:            Authenticated BinanceClient instance.
            llm_provider:      LLM provider (default: "deepseek").
            model:             Model name (default: "deepseek-chat").
            max_debate_rounds: Bull/Bear debate rounds (default: 1).
        """
        self.client = client
        self.llm_provider = llm_provider
        self.model = model
        self.max_debate_rounds = max_debate_rounds
 
        self._ta_graph = self._init_trading_agents()
        logger.info(
            f"CryptoAgent initialized | "
            f"Provider: {llm_provider} | Model: {model}"
        )
 
    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
 
    def get_signal(
        self,
        symbol: str,
        timeframe: str = "1h",
        candles: int = 100,
    ) -> dict:
        """
        Generate an AI trading signal for a crypto perpetual.
 
        Fetches market context from Binance, builds a structured
        prompt, runs TradingAgents analysis, and returns a normalized
        signal dict ready for the Neural Weighting Layer.
 
        Args:
            symbol:    Trading pair, e.g. "BTCUSDT".
            timeframe: Candle interval — "1h" or "1d".
            candles:   Number of candles for context (default: 100).
 
        Returns:
            Dict with keys:
                symbol, timeframe, agent_signal, action,
                confidence, reasoning, market_context, timestamp
 
            agent_signal is a float in [-1.0, +1.0]:
                +1.0 = strong BUY
                -1.0 = strong SELL
                 0.0 = HOLD
 
        Raises:
            ValueError: If symbol or timeframe is not supported.
        """
        self._validate_symbol(symbol)
        self._validate_timeframe(timeframe)
 
        logger.info(f"Generating signal | {symbol} {timeframe}")
 
        # 1. Fetch market context from Binance
        context = self._build_market_context(symbol, timeframe, candles)
 
        # 2. Run TradingAgents analysis
        raw_decision = self._run_agents(symbol, context)
 
        # 3. Parse and normalize the decision
        signal = self._parse_decision(symbol, timeframe, raw_decision, context)
 
        logger.info(
            f"Signal generated | {symbol} | "
            f"action={signal['action']} | "
            f"score={signal['agent_signal']:.3f} | "
            f"confidence={signal['confidence']}"
        )
        return signal
 
    def get_signals_all(self, timeframe: str = "1h") -> list[dict]:
        """
        Generate signals for all supported symbols (BTC, ETH, SOL).
 
        Args:
            timeframe: Candle interval — "1h" or "1d".
 
        Returns:
            List of signal dicts, one per symbol.
        """
        signals = []
        for symbol in SUPPORTED_SYMBOLS:
            try:
                signal = self.get_signal(symbol, timeframe)
                signals.append(signal)
            except Exception as e:
                logger.error(f"Signal failed for {symbol}: {e}")
                signals.append(self._empty_signal(symbol, timeframe, str(e)))
        return signals
 
    # -----------------------------------------------------------------------
    # Market Context Builder
    # -----------------------------------------------------------------------
 
    def _build_market_context(
        self,
        symbol: str,
        timeframe: str,
        candles: int,
    ) -> dict:
        """
        Fetch and structure market data for agent reasoning.
 
        Combines OHLCV, funding rates, open interest, and mark price
        into a single context dict passed to the LLM.
 
        Args:
            symbol:    Trading pair.
            timeframe: Candle interval.
            candles:   Number of candles to fetch.
 
        Returns:
            Structured context dict with market data summaries.
        """
        context = {}
 
        # OHLCV data
        try:
            ohlcv = self.client.get_ohlcv(symbol, timeframe, limit=candles)
            context["ohlcv_summary"] = self._summarize_ohlcv(ohlcv)
            context["current_price"] = float(ohlcv["close"].iloc[-1])
            context["price_change_pct"] = float(
                (ohlcv["close"].iloc[-1] - ohlcv["close"].iloc[-candles]) /
                ohlcv["close"].iloc[-candles] * 100
            )
        except Exception as e:
            logger.warning(f"OHLCV fetch failed for {symbol}: {e}")
            context["ohlcv_summary"] = "Unavailable"
            context["current_price"] = 0.0
            context["price_change_pct"] = 0.0
 
        # Funding rate
        try:
            funding = self.client.get_funding_rates(symbol, limit=10)
            latest_funding = float(funding["funding_rate"].iloc[-1])
            avg_funding = float(funding["funding_rate"].mean())
            context["funding_rate"] = latest_funding
            context["funding_rate_avg_10"] = avg_funding
            context["funding_sentiment"] = self._interpret_funding(latest_funding)
        except Exception as e:
            logger.warning(f"Funding rate fetch failed for {symbol}: {e}")
            context["funding_rate"] = 0.0
            context["funding_rate_avg_10"] = 0.0
            context["funding_sentiment"] = "neutral"
 
        # Open interest
        try:
            oi = self.client.get_open_interest(symbol)
            context["open_interest"] = float(oi["open_interest"].iloc[-1])
        except Exception as e:
            logger.warning(f"Open interest fetch failed for {symbol}: {e}")
            context["open_interest"] = 0.0
 
        # Mark price
        try:
            mark = self.client.get_mark_price(symbol)
            context["mark_price"] = mark["mark_price"]
            context["index_price"] = mark["index_price"]
            context["next_funding_time"] = str(mark["next_funding_time"])
        except Exception as e:
            logger.warning(f"Mark price fetch failed for {symbol}: {e}")
            context["mark_price"] = context.get("current_price", 0.0)
 
        context["symbol"] = symbol
        context["timeframe"] = timeframe
        context["timestamp"] = datetime.now(timezone.utc).isoformat()
 
        return context
 
    def _summarize_ohlcv(self, df: pd.DataFrame) -> str:
        """
        Summarize OHLCV data into a compact string for the LLM.
 
        Keeps the summary short to minimize token usage.
 
        Args:
            df: OHLCV DataFrame from BinanceClient.
 
        Returns:
            Compact market summary string.
        """
        if df.empty:
            return "No data available"
 
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
 
        high_20 = df["high"].tail(20).max()
        low_20 = df["low"].tail(20).min()
        avg_volume = df["volume"].tail(20).mean()
        latest_volume = df["volume"].iloc[-1]
        volume_ratio = latest_volume / avg_volume if avg_volume > 0 else 1.0
 
        price_change = (
            (latest["close"] - prev["close"]) / prev["close"] * 100
        )
 
        return (
            f"Current: {latest['close']:.4f} | "
            f"Change: {price_change:+.2f}% | "
            f"High(20): {high_20:.4f} | Low(20): {low_20:.4f} | "
            f"Volume ratio vs avg: {volume_ratio:.2f}x"
        )
 
    @staticmethod
    def _interpret_funding(rate: float) -> str:
        """
        Interpret funding rate as market sentiment signal.
 
        Args:
            rate: Current funding rate (decimal, e.g. 0.0001).
 
        Returns:
            Sentiment string: "extreme_long", "bullish", "neutral",
                              "bearish", or "extreme_short".
        """
        if rate > FUNDING_EXTREME_LONG:
            return "extreme_long (longs paying heavily — potential reversal)"
        elif rate > 0.0003:
            return "bullish (moderate long bias)"
        elif rate < FUNDING_EXTREME_SHORT:
            return "extreme_short (shorts paying heavily — potential reversal)"
        elif rate < -0.0001:
            return "bearish (moderate short bias)"
        else:
            return "neutral"
 
    # -----------------------------------------------------------------------
    # TradingAgents Integration
    # -----------------------------------------------------------------------
 
    def _init_trading_agents(self):
        """
        Initialize TradingAgents graph with crypto-optimized config.
 
        Disables online tools (news/fundamentals) and configures
        the LLM provider for crypto perpetuals analysis.
 
        Returns:
            Configured TradingAgentsGraph instance.
        """
        try:
            from tradingagents.graph.trading_graph import TradingAgentsGraph
            from tradingagents.default_config import DEFAULT_CONFIG
 
            config = DEFAULT_CONFIG.copy()
            config["llm_provider"] = self.llm_provider
            config["deep_think_llm"] = self.model
            config["quick_think_llm"] = self.model
            config["max_debate_rounds"] = self.max_debate_rounds
 
            # Disable news/fundamentals — not relevant for crypto perps
            config["online_tools"] = False
 
            graph = TradingAgentsGraph(debug=False, config=config)
            logger.info("TradingAgents graph initialized")
            return graph
 
        except ImportError as e:
            raise ImportError(
                "TradingAgents not found. "
                "Run: pip install -e /path/to/TradingAgents"
            ) from e
 
    def _run_agents(self, symbol: str, context: dict) -> str:
        """
        Run TradingAgents analysis with crypto market context.
 
        Builds a crypto-specific prompt injecting Binance market data,
        then runs the agent graph and extracts the final decision.
 
        Args:
            symbol:  Trading pair.
            context: Market context dict from _build_market_context.
 
        Returns:
            Raw decision string from TradingAgents.
        """
        # Build crypto-aware prompt for the agents
        prompt = self._build_crypto_prompt(symbol, context)
 
        try:
            # TradingAgents propagate takes (ticker, date)
            # We use the symbol as ticker and today as date
            trade_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
 
            _, decision = self._ta_graph.propagate(
                prompt,
                trade_date,
            )
            return str(decision) if decision else "HOLD"
 
        except Exception as e:
            logger.error(f"TradingAgents run failed for {symbol}: {e}")
            return "HOLD"
 
    def _build_crypto_prompt(self, symbol: str, context: dict) -> str:
        """
        Build a crypto-specific analysis prompt for TradingAgents.
 
        Injects Binance market data so agents reason about crypto
        perpetuals rather than stock fundamentals.
 
        Args:
            symbol:  Trading pair.
            context: Market context dict.
 
        Returns:
            Formatted prompt string.
        """
        base = symbol.replace("USDT", "")
 
        return (
            f"{base} PERPETUAL FUTURES ANALYSIS\n\n"
            f"Asset: {symbol} (USDT-margined perpetual)\n"
            f"Timeframe: {context['timeframe']}\n"
            f"Current Price: {context['current_price']:.4f} USDT\n"
            f"Mark Price: {context.get('mark_price', 'N/A')} USDT\n"
            f"Price Change: {context['price_change_pct']:+.2f}%\n\n"
            f"MARKET DATA:\n"
            f"{context['ohlcv_summary']}\n\n"
            f"PERP-SPECIFIC DATA:\n"
            f"Funding Rate: {context['funding_rate']:.6f} "
            f"({context['funding_rate'] * 100:.4f}%)\n"
            f"Avg Funding (10 periods): "
            f"{context['funding_rate_avg_10']:.6f}\n"
            f"Funding Sentiment: {context['funding_sentiment']}\n"
            f"Open Interest: {context['open_interest']:,.0f} contracts\n"
            f"Next Funding: {context.get('next_funding_time', 'N/A')}\n\n"
            f"TASK: Analyze {base} perpetual futures and provide a "
            f"BUY, SELL, or HOLD recommendation based on technical "
            f"analysis and funding rate dynamics. Focus on:\n"
            f"1. Price trend and momentum\n"
            f"2. Funding rate extremes (contrarian signals)\n"
            f"3. Volume anomalies\n"
            f"4. Risk/reward for entering a position now\n"
        )
 
    # -----------------------------------------------------------------------
    # Decision Parser
    # -----------------------------------------------------------------------
 
    def _parse_decision(
        self,
        symbol: str,
        timeframe: str,
        raw_decision: str,
        context: dict,
    ) -> dict:
        """
        Parse TradingAgents decision into a normalized signal dict.
 
        Extracts action (BUY/SELL/HOLD) from the raw decision text,
        maps it to a numeric score, and packages everything into a
        clean dict for the Neural Weighting Layer.
 
        Args:
            symbol:       Trading pair.
            timeframe:    Candle interval.
            raw_decision: Raw string output from TradingAgents.
            context:      Market context dict.
 
        Returns:
            Normalized signal dict.
        """
        action = self._extract_action(raw_decision)
        score = self._action_to_score(action, raw_decision)
        confidence = self._estimate_confidence(raw_decision)
 
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "agent_signal": round(score, 4),
            "action": action,
            "confidence": confidence,
            "reasoning": raw_decision[:500] if raw_decision else "No reasoning",
            "market_context": {
                "price": context.get("current_price"),
                "funding_rate": context.get("funding_rate"),
                "funding_sentiment": context.get("funding_sentiment"),
                "open_interest": context.get("open_interest"),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
 
    @staticmethod
    def _extract_action(text: str) -> str:
        """
        Extract BUY/SELL/HOLD action from raw decision text.
 
        Args:
            text: Raw decision string from TradingAgents.
 
        Returns:
            "BUY", "SELL", or "HOLD".
        """
        if not text:
            return "HOLD"
 
        text_upper = text.upper()
 
        # Look for explicit action keywords
        # Check SELL before BUY to avoid "DO NOT BUY" → BUY
        if "SELL" in text_upper or "SHORT" in text_upper:
            return "SELL"
        if "BUY" in text_upper or "LONG" in text_upper:
            return "BUY"
        return "HOLD"
 
    @staticmethod
    def _action_to_score(action: str, text: str) -> float:
        """
        Convert action + text to numeric score in [-1.0, +1.0].
 
        Adjusts base score based on confidence keywords in the text.
 
        Args:
            action: "BUY", "SELL", or "HOLD".
            text:   Full decision text for confidence adjustment.
 
        Returns:
            Float score in [-1.0, +1.0].
        """
        base_scores = {"BUY": 0.6, "SELL": -0.6, "HOLD": 0.0}
        score = base_scores.get(action, 0.0)
 
        if not text:
            return score
 
        text_upper = text.upper()
 
        # Boost score for strong conviction keywords
        strong_positive = ["STRONG BUY", "HIGHLY BULLISH", "STRONG UPTREND"]
        strong_negative = ["STRONG SELL", "HIGHLY BEARISH", "STRONG DOWNTREND"]
        weak_positive = ["SLIGHTLY BULLISH", "WEAK BUY", "CAUTIOUS BUY"]
        weak_negative = ["SLIGHTLY BEARISH", "WEAK SELL", "CAUTIOUS SELL"]
 
        if any(kw in text_upper for kw in strong_positive):
            score = min(1.0, abs(score) + 0.3) * (1 if score >= 0 else -1)
        elif any(kw in text_upper for kw in strong_negative):
            score = -min(1.0, abs(score) + 0.3)
        elif any(kw in text_upper for kw in weak_positive):
            score = min(1.0, abs(score) - 0.2) * (1 if score >= 0 else -1)
        elif any(kw in text_upper for kw in weak_negative):
            score = -max(0.0, abs(score) - 0.2)
 
        return round(score, 4)
 
    @staticmethod
    def _estimate_confidence(text: str) -> str:
        """
        Estimate confidence level from decision text.
 
        Args:
            text: Raw decision string.
 
        Returns:
            "high", "medium", or "low".
        """
        if not text:
            return "low"
 
        text_upper = text.upper()
        high_keywords = ["STRONG", "CLEAR", "DEFINITIVE", "HIGH CONFIDENCE"]
        low_keywords = ["UNCERTAIN", "UNCLEAR", "MIXED", "WAIT", "CAUTION"]
 
        if any(kw in text_upper for kw in high_keywords):
            return "high"
        if any(kw in text_upper for kw in low_keywords):
            return "low"
        return "medium"
 
    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
 
    @staticmethod
    def _empty_signal(symbol: str, timeframe: str, error: str) -> dict:
        """Return a neutral signal when analysis fails."""
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "agent_signal": 0.0,
            "action": "HOLD",
            "confidence": "low",
            "reasoning": f"Signal generation failed: {error}",
            "market_context": {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
 
    @staticmethod
    def _validate_symbol(symbol: str) -> None:
        """Raise ValueError if symbol is not supported."""
        if symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(
                f"Unsupported symbol: {symbol}. "
                f"Supported: {SUPPORTED_SYMBOLS}"
            )
 
    @staticmethod
    def _validate_timeframe(timeframe: str) -> None:
        """Raise ValueError if timeframe is not supported."""
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {timeframe}. "
                f"Supported: {SUPPORTED_TIMEFRAMES}"
            )