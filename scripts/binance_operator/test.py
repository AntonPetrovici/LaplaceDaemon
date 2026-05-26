import sys

sys.path.append("F:\\Trading PipeLine\\scripts")

# test_crypto_agent.py
from binance_operator.client import BinanceClient
from trading_agents.crypto_agent import CryptoAgent

def test():
    print("\n=== 1. INIT ===")
    client = BinanceClient()
    agent = CryptoAgent(client)
    print("Agent initialized OK")

    print("\n=== 2. SINGLE SIGNAL (BTC 1h) ===")
    signal = agent.get_signal("BTCUSDT", timeframe="1h")
    print(f"Action:    {signal['action']}")
    print(f"Score:     {signal['agent_signal']}")
    print(f"Confidence:{signal['confidence']}")
    print(f"Funding:   {signal['market_context']['funding_sentiment']}")
    print(f"Reasoning: {signal['reasoning'][:200]}")

    print("\n=== 3. ALL SYMBOLS ===")
    signals = agent.get_signals_all("1h")
    for s in signals:
        print(f"{s['symbol']}: {s['action']} | score={s['agent_signal']} | {s['confidence']}")

if __name__ == "__main__":
    test()
    input("\nPress Enter to exit...")