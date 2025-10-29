# QUOTEX-LIVE-3CANDLES-BOT
quotex-future-candles (2).zip
import asyncio
import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from pyquotex.stable_api import Quotex
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import EMAIndicator, MACD, ADXIndicator, SMAIndicator, PSARIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO

load_dotenv(override=False)

# UTC+6 timezone
UTC_PLUS_6 = timezone(timedelta(hours=6))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QuotexSignalsBot:
    def __init__(self, signal_callback=None, result_callback=None):
        self.quotex_email = os.getenv('QUOTEX_EMAIL')
        self.quotex_password = os.getenv('QUOTEX_PASSWORD')

        if not all([self.quotex_email, self.quotex_password]):
            raise ValueError("Missing required environment variables. Please check your .env file.")

        self.client = None
        self.signal_callback = signal_callback
        self.result_callback = result_callback
        self.latest_signal = None
        self.all_assets = ['USDARS_otc', 'USDBRL_otc', 'USDMXN_otc', 'NZDJPY_otc', 'USDCAD_otc']
        self.timeframe = 60
        self.signal_history = []
        self.special_signal_history = []
        self.min_payout = 80
        self.max_payout = 98
        self.active_signals = []
        self.signal_counter = 0
        self.pair_last_send_time = {}
        self.pair_cooldown_minutes = 3

    async def connect_quotex(self):
        """Connect to Quotex account"""
        try:
            self.client = Quotex(
                email=self.quotex_email,
                password=self.quotex_password,
                lang="en"
            )

            check, reason = await self.client.connect()

            if check:
                logger.info("âœ… Successfully connected to Quotex")
                return True
            else:
                logger.error(f"â�Œ Failed to connect to Quotex: {reason}")
                return False

        except Exception as e:
            error_msg = str(e)
            logger.error(f"â�Œ Quotex connection error: {error_msg}")

            if "Login failed" in error_msg:
                logger.error("ðŸ“§ Please verify your Quotex credentials are correct:")
                logger.error(f"   - Email: {self.quotex_email}")
                logger.error("   - Check QUOTEX_PASSWORD in Secrets")
                logger.error("   - Ensure 2FA is disabled or you can enter the PIN code")
                logger.error("   - Try logging in manually at https://qxbroker.com to verify")

            return False

    async def get_current_price(self, asset):
        """Get current price for an asset"""
        try:
            df = await self.get_candles(asset, duration=5)
            if df is not None and len(df) > 0:
                return df.iloc[-1]['close']
            return None
        except Exception as e:
            logger.error(f"â�Œ Error getting current price for {asset}: {str(e)}")
            return None

    async def check_signal_results(self):
        """Check results of active signals and update with close prices"""
        now = datetime.now(UTC_PLUS_6)
        signals_to_remove = []

        for i, signal in enumerate(self.active_signals):
            expiry_time = signal.get('expiry_time')
            if expiry_time and now >= expiry_time:
                asset = signal['asset']
                entry_price = signal['entry_price']
                direction = signal['direction']

                close_price = await self.get_current_price(asset)

                if close_price:
                    if direction == 'CALL':
                        result = 'WIN' if close_price > entry_price else 'LOSS'
                    else:
                        result = 'WIN' if close_price < entry_price else 'LOSS'

                    signal['close_price'] = close_price
                    signal['result'] = result

                    logger.info(f"ðŸ“Š Signal Result: {asset} {direction} - {result}")
                    logger.info(f"   Entry: {entry_price} | Close: {close_price}")

                    # Call the callback to notify app about result
                    if self.result_callback:
                        try:
                            if asyncio.iscoroutinefunction(self.result_callback):
                                await self.result_callback(signal)
                            else:
                                self.result_callback(signal)
                        except Exception as e:
                            logger.error(f"â�Œ Error calling result_callback: {str(e)}")

                    # Only mark for removal if we successfully got the close price
                    signals_to_remove.append(i)
                else:
                    logger.warning(f"âš ï¸� Failed to get close price for {asset}, will retry next cycle")

        # Remove processed signals in reverse order to maintain indices
        for idx in reversed(signals_to_remove):
            self.active_signals.pop(idx)

    def detect_candlestick_patterns(self, df):
        """Detect candlestick patterns for enhanced signal generation"""
        patterns = {
            'hammer': 0,
            'shooting_star': 0,
            'bullish_engulfing': 0,
            'bearish_engulfing': 0,
            'doji': 0,
            'pin_bar_bull': 0,
            'pin_bar_bear': 0,
            'three_white_soldiers': 0,
            'three_black_crows': 0
        }

        if len(df) < 4:
            return patterns

        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]
        prev_3 = df.iloc[-4]

        body = abs(last['close'] - last['open'])
        candle_range = last['high'] - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])
        lower_wick = min(last['open'], last['close']) - last['low']

        prev_body = abs(prev['close'] - prev['open'])

        if candle_range > 0 and lower_wick > body * 2 and upper_wick < body * 0.3 and last['close'] > last['open']:
            patterns['hammer'] = 35

        if candle_range > 0 and upper_wick > body * 2 and lower_wick < body * 0.3 and last['close'] < last['open']:
            patterns['shooting_star'] = 35

        if (prev['close'] < prev['open'] and
            last['close'] > last['open'] and
            last['open'] <= prev['close'] and
            last['close'] >= prev['open']):
            patterns['bullish_engulfing'] = 40

        if (prev['close'] > prev['open'] and
            last['close'] < last['open'] and
            last['open'] >= prev['close'] and
            last['close'] <= prev['open']):
            patterns['bearish_engulfing'] = 40

        if body < candle_range * 0.1 and candle_range > 0:
            patterns['doji'] = 15

        if candle_range > 0 and lower_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bull'] = 30

        if candle_range > 0 and upper_wick > candle_range * 0.6 and body < candle_range * 0.3:
            patterns['pin_bar_bear'] = 30

        if (prev_2['close'] > prev_2['open'] and
            prev['close'] > prev['open'] and
            last['close'] > last['open'] and
            prev['close'] > prev_2['close'] and
            last['close'] > prev['close']):
            patterns['three_white_soldiers'] = 45

        if (prev_2['close'] < prev_2['open'] and
            prev['close'] < prev['open'] and
            last['close'] < last['open'] and
            prev['close'] < prev_2['close'] and
            last['close'] < prev['close']):
            patterns['three_black_crows'] = 45

        return patterns

    def detect_order_blocks(self, df):
        """Detect institutional order blocks - Enhanced for liquidation zones"""
        order_blocks = {'bullish_ob': 0, 'bearish_ob': 0, 'strength': 0}

        if len(df) < 15:
            return order_blocks

        recent = df.tail(15)
        avg_range = (recent['high'] - recent['low']).mean()

        for i in range(-15, -1):
            try:
                curr = df.iloc[i]
                next_candle = df.iloc[i + 1]
                curr_range = curr['high'] - curr['low']
                next_range = next_candle['high'] - next_candle['low']

                if (curr['close'] < curr['open'] and
                    next_candle['close'] > next_candle['open'] and
                    next_candle['close'] > curr['high']):

                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bullish_ob'] = 55
                        order_blocks['strength'] = 2
                    else:
                        order_blocks['bullish_ob'] = 45
                        order_blocks['strength'] = 1
                    break

                if (curr['close'] > curr['open'] and
                    next_candle['close'] < next_candle['open'] and
                    next_candle['close'] < curr['low']):

                    if curr_range > avg_range * 1.5 or next_range > avg_range * 1.5:
                        order_blocks['bearish_ob'] = 55
                        order_blocks['strength'] = 2
                    else:
                        order_blocks['bearish_ob'] = 45
                        order_blocks['strength'] = 1
                    break
            except:
                continue

        return order_blocks

    def detect_fair_value_gap(self, df):
        """Detect Fair Value Gaps (FVG) - imbalance zones"""
        fvg = {'bullish_fvg': 0, 'bearish_fvg': 0}

        if len(df) < 3:
            return fvg

        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]

        if prev_2['high'] < curr['low']:
            gap_size = (curr['low'] - prev_2['high']) / prev_2['high']
            if gap_size > 0.0005:
                fvg['bullish_fvg'] = 35

        if prev_2['low'] > curr['high']:
            gap_size = (prev_2['low'] - curr['high']) / curr['high']
            if gap_size > 0.0005:
                fvg['bearish_fvg'] = 35

        return fvg

    def detect_break_of_structure(self, df):
        """Detect Break of Structure (BOS) and Market Structure Shift (MSS)"""
        bos = {'bullish_bos': 0, 'bearish_bos': 0}

        if len(df) < 20:
            return bos

        recent_highs = df['high'].tail(10)
        recent_lows = df['low'].tail(10)
        current_price = df.iloc[-1]['close']

        recent_high = recent_highs.max()
        if current_price > recent_high * 1.0003:
            bos['bullish_bos'] = 45

        recent_low = recent_lows.min()
        if current_price < recent_low * 0.9997:
            bos['bearish_bos'] = 45

        return bos

    def detect_liquidity_grab(self, df):
        """Detect liquidity sweep/grab patterns - Enhanced for liquidation zones"""
        liquidity = {'buy_liquidity_grab': 0, 'sell_liquidity_grab': 0, 'stop_hunt': False}

        if len(df) < 10:
            return liquidity

        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]

        recent_10 = df.tail(10)
        highs = recent_10['high'].values
        lows = recent_10['low'].values

        if len(lows) >= 3:
            equal_lows = [l for l in lows[:-1] if abs(l - lows[-2]) / lows[-2] < 0.001]

            if len(equal_lows) >= 2:
                min_eq_low = min(equal_lows)

                wick_below = curr['low'] < min_eq_low
                strong_reversal = curr['close'] > curr['open'] and curr['close'] > prev['high']
                long_lower_wick = (min(curr['open'], curr['close']) - curr['low']) > (curr['high'] - curr['low']) * 0.4

                if wick_below and strong_reversal:
                    liquidity['buy_liquidity_grab'] = 65
                    liquidity['stop_hunt'] = True
                elif wick_below and long_lower_wick and curr['close'] > curr['open']:
                    liquidity['buy_liquidity_grab'] = 55
                    liquidity['stop_hunt'] = True

        if len(highs) >= 3:
            equal_highs = [h for h in highs[:-1] if abs(h - highs[-2]) / highs[-2] < 0.001]

            if len(equal_highs) >= 2:
                max_eq_high = max(equal_highs)

                wick_above = curr['high'] > max_eq_high
                strong_reversal = curr['close'] < curr['open'] and curr['close'] < prev['low']
                long_upper_wick = (curr['high'] - max(curr['open'], curr['close'])) > (curr['high'] - curr['low']) * 0.4

                if wick_above and strong_reversal:
                    liquidity['sell_liquidity_grab'] = 65
                    liquidity['stop_hunt'] = True
                elif wick_above and long_upper_wick and curr['close'] < curr['open']:
                    liquidity['sell_liquidity_grab'] = 55
                    liquidity['stop_hunt'] = True

        return liquidity

    def detect_support_resistance_flip(self, df):
        """Detect support becoming resistance and vice versa"""
        sr_flip = {'support_to_resistance': 0, 'resistance_to_support': 0}

        if len(df) < 15:
            return sr_flip

        curr_price = df.iloc[-1]['close']
        prev_price = df.iloc[-2]['close']

        recent_data = df.tail(15)
        pivot_highs = recent_data.nlargest(3, 'high')['high'].mean()
        pivot_lows = recent_data.nsmallest(3, 'low')['low'].mean()

        if prev_price < pivot_highs and curr_price > pivot_highs:
            sr_flip['resistance_to_support'] = 35

        if prev_price > pivot_lows and curr_price < pivot_lows:
            sr_flip['support_to_resistance'] = 35

        return sr_flip

    def detect_power_of_three(self, df):
        """Detect Power of Three pattern: Accumulation â†’ Manipulation â†’ Expansion"""
        pot = {'bullish_pot': 0, 'bearish_pot': 0}

        if len(df) < 10:
            return pot

        recent = df.tail(10)

        volatility = recent['high'] - recent['low']
        avg_volatility = volatility.mean()

        last_3 = df.tail(3)

        if (volatility.iloc[-4:-1].mean() < avg_volatility * 0.7 and
            last_3.iloc[1]['low'] < last_3.iloc[0]['low'] and
            last_3.iloc[2]['close'] > last_3.iloc[0]['high']):
            pot['bullish_pot'] = 55

        if (volatility.iloc[-4:-1].mean() < avg_volatility * 0.7 and
            last_3.iloc[1]['high'] > last_3.iloc[0]['high'] and
            last_3.iloc[2]['close'] < last_3.iloc[0]['low']):
            pot['bearish_pot'] = 55

        return pot

    def detect_institutional_candle(self, df):
        """Detect large institutional candles with significant volume/range"""
        inst = {'bullish_inst': 0, 'bearish_inst': 0}

        if len(df) < 20:
            return inst

        curr = df.iloc[-1]
        avg_range = (df['high'] - df['low']).tail(20).mean()
        curr_range = curr['high'] - curr['low']

        if curr_range > avg_range * 2:
            if curr['close'] > curr['open']:
                inst['bullish_inst'] = 40
            else:
                inst['bearish_inst'] = 40

        return inst

    def detect_double_top_bottom(self, df):
        """Detect Double Top and Double Bottom reversal patterns"""
        patterns = {'double_top': 0, 'double_bottom': 0}

        if len(df) < 20:
            return patterns

        recent = df.tail(20)
        highs = recent['high'].values
        lows = recent['low'].values
        current_price = df.iloc[-1]['close']

        peaks = []
        for i in range(2, len(highs) - 2):
            if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1] and highs[i] > highs[i+2]:
                peaks.append((i, highs[i]))

        if len(peaks) >= 2:
            last_two_peaks = peaks[-2:]
            if abs(last_two_peaks[0][1] - last_two_peaks[1][1]) / last_two_peaks[0][1] < 0.002:
                middle_low = min(lows[last_two_peaks[0][0]:last_two_peaks[1][0]])
                if current_price < middle_low:
                    patterns['double_top'] = 45

        troughs = []
        for i in range(2, len(lows) - 2):
            if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1] and lows[i] < lows[i+2]:
                troughs.append((i, lows[i]))

        if len(troughs) >= 2:
            last_two_troughs = troughs[-2:]
            if abs(last_two_troughs[0][1] - last_two_troughs[1][1]) / last_two_troughs[0][1] < 0.002:
                middle_high = max(highs[last_two_troughs[0][0]:last_two_troughs[1][0]])
                if current_price > middle_high:
                    patterns['double_bottom'] = 45

        return patterns

    def detect_candle_trap(self, df):
        """Detect Candle Trap Pattern (fake breakout followed by reversal)"""
        trap = {'bullish_trap': 0, 'bearish_trap': 0}

        if len(df) < 10:
            return trap

        recent = df.tail(10)
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        prev_2 = df.iloc[-3]

        recent_high = recent['high'].iloc[:-1].max()
        recent_low = recent['low'].iloc[:-1].min()

        if (prev['close'] < recent_low and
            curr['close'] > prev['open'] and
            curr['close'] > recent_low):
            trap['bullish_trap'] = 40

        if (prev['close'] > recent_high and
            curr['close'] < prev['open'] and
            curr['close'] < recent_high):
            trap['bearish_trap'] = 40

        return trap

    def detect_exhaustion_patterns(self, df):
        """Detect M1/M2 and W1/W2 exhaustion patterns"""
        exhaustion = {
            'm1': 0, 'm2': 0,
            'w1': 0, 'w2': 0,
            'pattern_type': None
        }

        if len(df) < 25:
            return exhaustion

        recent = df.tail(25)
        curr = df.iloc[-1]

        highs = []
        lows = []

        for i in range(2, len(recent) - 2):
            if (recent.iloc[i]['high'] > recent.iloc[i-1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i-2]['high'] and
                recent.iloc[i]['high'] > recent.iloc[i+1]['high'] and 
                recent.iloc[i]['high'] > recent.iloc[i+2]['high']):
                highs.append((i, recent.iloc[i]['high']))

            if (recent.iloc[i]['low'] < recent.iloc[i-1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i-2]['low'] and
                recent.iloc[i]['low'] < recent.iloc[i+1]['low'] and 
                recent.iloc[i]['low'] < recent.iloc[i+2]['low']):
                lows.append((i, recent.iloc[i]['low']))

        if len(highs) >= 2 and len(lows) >= 1:
            if highs[-1][1] < highs[-2][1]:
                if curr['close'] > recent.iloc[0]['close']:
                    exhaustion['m1'] = 50
                    exhaustion['pattern_type'] = 'M1'

   import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv
from pyquotex.stable_api import Quotex
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import EMAIndicator, MACD, ADXIndicator, SMAIndicator, PSARIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from telegram import Bot, Update
from telegram.ext import Application, CommandHandler, ContextTypes
from telegram.error import TelegramError
import logging
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from io import BytesIO

# Load environment variables from .env file if it exists
load_dotenv(override=False)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QuotexSignalsBot:
    def __init__(self):
        self.quotex_email = os.getenv('QUOTEX_EMAIL'