import logging
from typing import Optional

import pandas as pd
from config import API_KEY, SECRET_KEY
from binance.um_futures import UMFutures
from binance.error import ClientError, ServerError

# ---------------------------------------------------------------------------
# Environment & Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LaplaceDaemon.BinanceClient")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TESTNET_BASE_URL = "https://testnet.binancefuture.com"

SUPPORTED_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SUPPORTED_INTERVALS = ["1m", "5m", "15m", "1h", "4h", "1d"]

OHLCV_COLUMNS = [
    "timestamp", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

# ---------------------------------------------------------------------------
# Client Class
# ---------------------------------------------------------------------------


class BinanceClient:
    """
    Binance Futures Testnet client for LaplaceDaemon.

    Provides clean, reusable methods for:
        - Market data collection (OHLCV, funding rates, open interest)
        - Order execution (market & limit orders)
        - Leverage and margin configuration

    All market data methods return pandas DataFrames.
    All order methods return normalized dicts.

    Attributes:
        client (UMFutures): Authenticated Binance UM Futures session.
    """

    def __init__(self) -> None:
        """Initialize the client by loading credentials and connecting."""
        self.client = self._connect()

    # -----------------------------------------------------------------------
    # 1. Connection Layer
    # -----------------------------------------------------------------------

    def _connect(self) -> UMFutures:
        """
        Load API credentials from environment and initialize
        a Binance UM Futures Testnet session.

        Returns:
            UMFutures: Authenticated testnet session.

        Raises:
            EnvironmentError: If API credentials are missing.
            RuntimeError: If the connection test fails.
        """
        api_key = API_KEY
        api_secret = SECRET_KEY

        if not api_key or not api_secret:
            raise EnvironmentError(
                "BINANCE_API_KEY and BINANCE_API_SECRET must be set in .env"
            )

        client = UMFutures(
            key=api_key,
            secret=api_secret,
            base_url=TESTNET_BASE_URL,
        )

        # Verify connection with a lightweight ping
        try:
            client.ping()
            server_time = client.time()
            logger.info(
                "Connected to Binance Futures Testnet | "
                f"Server time: {server_time['serverTime']}"
            )
        except (ClientError, ServerError) as e:
            raise RuntimeError(f"Binance Testnet connection failed: {e}") from e

        return client

    # -----------------------------------------------------------------------
    # 2. Market Data Collection
    # -----------------------------------------------------------------------

    def get_ohlcv(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candlestick data for a futures symbol.

        Args:
            symbol:     Trading pair, e.g. "BTCUSDT".
            interval:   Candle interval, e.g. "1h" or "1d".
            limit:      Number of candles to fetch (max 1500).
            start_time: Optional start timestamp in milliseconds.
            end_time:   Optional end timestamp in milliseconds.

        Returns:
            DataFrame with columns:
                timestamp, open, high, low, close, volume,
                quote_volume, trades, taker_buy_base, taker_buy_quote

        Raises:
            ValueError: If symbol or interval is not supported.
        """
        self._validate_symbol(symbol)
        self._validate_interval(interval)

        params: dict = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        try:
            raw = self.client.klines(**params)
        except (ClientError, ServerError) as e:
            logger.error(f"get_ohlcv failed for {symbol} {interval}: {e}")
            raise

        df = pd.DataFrame(raw, columns=OHLCV_COLUMNS)

        # Normalize types
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)

        numeric_cols = ["open", "high", "low", "close", "volume",
                        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
        df[numeric_cols] = df[numeric_cols].astype(float)

        # Drop raw fields not needed downstream
        df.drop(columns=["close_time", "ignore"], inplace=True)

        logger.info(f"OHLCV fetched | {symbol} {interval} | {len(df)} candles")
        return df

    def get_funding_rates(
        self,
        symbol: str,
        limit: int = 100,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fetch historical funding rate data for a futures symbol.

        Funding rates are paid/received every 8 hours between
        long and short holders. Critical for PnL simulation.

        Args:
            symbol:     Trading pair, e.g. "ETHUSDT".
            limit:      Number of records to fetch (max 1000).
            start_time: Optional start timestamp in milliseconds.
            end_time:   Optional end timestamp in milliseconds.

        Returns:
            DataFrame with columns:
                timestamp, symbol, funding_rate, mark_price
        """
        self._validate_symbol(symbol)

        params: dict = {"symbol": symbol, "limit": limit}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        try:
            raw = self.client.funding_rate(**params)
        except (ClientError, ServerError) as e:
            logger.error(f"get_funding_rates failed for {symbol}: {e}")
            raise

        df = pd.DataFrame(raw)

        df.rename(columns={
            "fundingTime": "timestamp",
            "fundingRate": "funding_rate",
            "markPrice": "mark_price",
        }, inplace=True)

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        df["funding_rate"] = df["funding_rate"].astype(float)

        if "mark_price" in df.columns:
            df["mark_price"] = df["mark_price"].astype(float)

        logger.info(f"Funding rates fetched | {symbol} | {len(df)} records")
        return df

    def get_open_interest(self, symbol: str) -> pd.DataFrame:
        """
        Fetch current open interest for a futures symbol.

        Open interest measures total outstanding contracts
        and is a key indicator of market participation.

        Args:
            symbol: Trading pair, e.g. "SOLUSDT".

        Returns:
            DataFrame with columns:
                timestamp, symbol, open_interest, open_interest_value
        """
        self._validate_symbol(symbol)

        try:
            raw = self.client.open_interest(symbol=symbol)
        except (ClientError, ServerError) as e:
            logger.error(f"get_open_interest failed for {symbol}: {e}")
            raise

        df = pd.DataFrame([raw])

        df.rename(columns={
            "openInterest": "open_interest",
            "time": "timestamp",
        }, inplace=True)

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        df["open_interest"] = df["open_interest"].astype(float)

        logger.info(f"Open interest fetched | {symbol} | {df['open_interest'].iloc[0]:.2f}")
        return df

    def get_mark_price(self, symbol: str) -> dict:
        """
        Fetch current mark price, index price, and estimated
        next funding rate for a symbol.

        Mark price is used for PnL and liquidation calculations —
        always prefer it over last trade price for simulations.

        Args:
            symbol: Trading pair, e.g. "BTCUSDT".

        Returns:
            Dict with keys:
                symbol, mark_price, index_price,
                estimated_settle_price, last_funding_rate,
                next_funding_time, timestamp
        """
        self._validate_symbol(symbol)

        try:
            raw = self.client.mark_price(symbol=symbol)
        except (ClientError, ServerError) as e:
            logger.error(f"get_mark_price failed for {symbol}: {e}")
            raise

        return {
            "symbol": raw["symbol"],
            "mark_price": float(raw["markPrice"]),
            "index_price": float(raw["indexPrice"]),
            "estimated_settle_price": float(raw.get("estimatedSettlePrice", 0)),
            "last_funding_rate": float(raw["lastFundingRate"]),
            "next_funding_time": pd.to_datetime(raw["nextFundingTime"], unit="ms", utc=True),
            "timestamp": pd.to_datetime(raw["time"], unit="ms", utc=True),
        }

    # -----------------------------------------------------------------------
    # 3. Order Execution
    # -----------------------------------------------------------------------

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        """
        Set leverage for a futures symbol before placing orders.

        Args:
            symbol:   Trading pair, e.g. "BTCUSDT".
            leverage: Leverage multiplier (1–125 depending on symbol).

        Returns:
            Raw response dict from Binance.
        """
        self._validate_symbol(symbol)

        try:
            response = self.client.change_leverage(
                symbol=symbol,
                leverage=leverage,
            )
            logger.info(f"Leverage set | {symbol} | {leverage}x")
            return response
        except (ClientError, ServerError) as e:
            logger.error(f"set_leverage failed for {symbol}: {e}")
            raise

    def set_margin_mode(self, symbol: str, mode: str = "ISOLATED") -> dict:
        """
        Set margin mode for a futures symbol.

        Isolated margin limits loss to the margin allocated
        to a single position — recommended for risk control.

        Args:
            symbol: Trading pair, e.g. "ETHUSDT".
            mode:   "ISOLATED" or "CROSSED".

        Returns:
            Raw response dict from Binance.
        """
        self._validate_symbol(symbol)

        if mode not in ("ISOLATED", "CROSSED"):
            raise ValueError(f"Invalid margin mode: {mode}. Use 'ISOLATED' or 'CROSSED'.")

        try:
            response = self.client.change_margin_type(
                symbol=symbol,
                marginType=mode,
            )
            logger.info(f"Margin mode set | {symbol} | {mode}")
            return response
        except ClientError as e:
            # Code -4046: already in this margin mode — not a real error
            if e.error_code == -4046:
                logger.info(f"Margin mode already {mode} for {symbol}")
                return {"msg": f"Already in {mode} mode"}
            logger.error(f"set_margin_mode failed for {symbol}: {e}")
            raise

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        leverage: int = 1,
    ) -> dict:
        """
        Place a market order on Binance Futures Testnet.

        Automatically configures leverage and isolated margin
        before submitting the order.

        Args:
            symbol:   Trading pair, e.g. "BTCUSDT".
            side:     "BUY" or "SELL".
            quantity: Order size in base asset units.
            leverage: Leverage multiplier (default: 1 = no leverage).

        Returns:
            Normalized dict with keys:
                order_id, symbol, side, type, quantity,
                status, price, timestamp
        """
        self._validate_symbol(symbol)
        self._validate_side(side)

        self.set_margin_mode(symbol, "ISOLATED")
        self.set_leverage(symbol, leverage)

        try:
            raw = self.client.new_order(
                symbol=symbol,
                side=side,
                type="MARKET",
                quantity=quantity,
            )
            order = self._normalize_order(raw)
            logger.info(
                f"Market order placed | {side} {quantity} {symbol} | "
                f"ID: {order['order_id']} | Status: {order['status']}"
            )
            return order
        except (ClientError, ServerError) as e:
            logger.error(f"place_market_order failed | {side} {quantity} {symbol}: {e}")
            raise

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        leverage: int = 1,
        time_in_force: str = "GTC",
    ) -> dict:
        """
        Place a limit order on Binance Futures Testnet.

        Automatically configures leverage and isolated margin
        before submitting the order.

        Args:
            symbol:        Trading pair, e.g. "ETHUSDT".
            side:          "BUY" or "SELL".
            quantity:      Order size in base asset units.
            price:         Limit price in USDT.
            leverage:      Leverage multiplier (default: 1).
            time_in_force: "GTC" (Good Till Cancel) or "IOC" or "FOK".

        Returns:
            Normalized dict with keys:
                order_id, symbol, side, type, quantity,
                status, price, timestamp
        """
        self._validate_symbol(symbol)
        self._validate_side(side)

        self.set_margin_mode(symbol, "ISOLATED")
        self.set_leverage(symbol, leverage)

        try:
            raw = self.client.new_order(
                symbol=symbol,
                side=side,
                type="LIMIT",
                quantity=quantity,
                price=price,
                timeInForce=time_in_force,
            )
            order = self._normalize_order(raw)
            logger.info(
                f"Limit order placed | {side} {quantity} {symbol} @ {price} | "
                f"ID: {order['order_id']} | Status: {order['status']}"
            )
            return order
        except (ClientError, ServerError) as e:
            logger.error(
                f"place_limit_order failed | {side} {quantity} {symbol} @ {price}: {e}"
            )
            raise

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """
        Cancel an open order by order ID.

        Args:
            symbol:   Trading pair, e.g. "BTCUSDT".
            order_id: Binance order ID to cancel.

        Returns:
            Normalized order dict with updated status.
        """
        self._validate_symbol(symbol)

        try:
            raw = self.client.cancel_order(symbol=symbol, orderId=order_id)
            order = self._normalize_order(raw)
            logger.info(f"Order cancelled | {symbol} | ID: {order_id}")
            return order
        except (ClientError, ServerError) as e:
            logger.error(f"cancel_order failed | {symbol} ID {order_id}: {e}")
            raise

    def get_position(self, symbol: str) -> Optional[dict]:
        """
        Fetch current open position for a symbol.

        Args:
            symbol: Trading pair, e.g. "SOLUSDT".

        Returns:
            Dict with position details, or None if no open position.
            Keys: symbol, side, size, entry_price,
                  unrealized_pnl, leverage, margin_type
        """
        self._validate_symbol(symbol)

        try:
            positions = self.client.get_position_risk(symbol=symbol)
        except (ClientError, ServerError) as e:
            logger.error(f"get_position failed for {symbol}: {e}")
            raise

        for pos in positions:
            amt = float(pos.get("positionAmt", 0))
            if amt != 0:
                return {
                    "symbol": pos["symbol"],
                    "side": "LONG" if amt > 0 else "SHORT",
                    "size": abs(amt),
                    "entry_price": float(pos["entryPrice"]),
                    "unrealized_pnl": float(pos["unRealizedProfit"]),
                    "leverage": int(pos["leverage"]),
                    "margin_type": pos["marginType"],
                }

        return None  # No open position

    def get_balance(self) -> dict:
        """
        Fetch USDT futures wallet balance.

        Returns:
            Dict with keys:
                total_balance, available_balance, unrealized_pnl
        """
        try:
            balances = self.client.balance()
        except (ClientError, ServerError) as e:
            logger.error(f"get_balance failed: {e}")
            raise

        for asset in balances:
            if asset["asset"] == "USDT":
                result = {
                    "total_balance": float(asset["balance"]),
                    "available_balance": float(asset["availableBalance"]),
                    "unrealized_pnl": float(asset.get("crossUnPnl", 0)),
                }
                logger.info(
                    f"Balance fetched | Total: {result['total_balance']:.2f} USDT | "
                    f"Available: {result['available_balance']:.2f} USDT"
                )
                return result

        return {"total_balance": 0.0, "available_balance": 0.0, "unrealized_pnl": 0.0}

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize_order(raw: dict) -> dict:
        """
        Normalize a raw Binance order response into a clean dict.

        Args:
            raw: Raw order response from Binance API.

        Returns:
            Normalized dict with consistent key names.
        """
        return {
            "order_id": raw.get("orderId"),
            "symbol": raw.get("symbol"),
            "side": raw.get("side"),
            "type": raw.get("type"),
            "quantity": float(raw.get("origQty", 0)),
            "status": raw.get("status"),
            "price": float(raw.get("avgPrice") or raw.get("price") or 0),
            "timestamp": pd.to_datetime(raw.get("updateTime"), unit="ms", utc=True),
        }

    @staticmethod
    def _validate_symbol(symbol: str) -> None:
        """Raise ValueError if symbol is not in the supported list."""
        if symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(
                f"Unsupported symbol: {symbol}. "
                f"Supported: {SUPPORTED_SYMBOLS}"
            )

    @staticmethod
    def _validate_interval(interval: str) -> None:
        """Raise ValueError if interval is not in the supported list."""
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(
                f"Unsupported interval: {interval}. "
                f"Supported: {SUPPORTED_INTERVALS}"
            )

    @staticmethod
    def _validate_side(side: str) -> None:
        """Raise ValueError if side is not BUY or SELL."""
        if side not in ("BUY", "SELL"):
            raise ValueError(f"Invalid side: {side}. Use 'BUY' or 'SELL'.")