"""
Order Book Feature Engineering Toolkit

Extracted and refactored from the original tolrem.py.
Contains only the functional, exchange-agnostic logic for:
- Order book parsing and normalization
- Volume/price feature extraction at multiple depth levels
- Heikin-Ashi candlestick transformation
- Feature vector construction for ML pipelines
- Liquidation price calculation

No exchange API clients, no trading logic, no notifications.
Pure data transformation functions.
"""

import numpy as np
import pandas as pd

# Default depth levels used across all feature extraction
DEFAULT_LEVELS = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250]


# ---------------------------------------------------------------------------
# Core order book primitives
# ---------------------------------------------------------------------------

def truncate(f, n):
    """Truncate float to n decimal places (floor, not round)."""
    return np.floor(f * 10 ** n) / 10 ** n


def perc_diff(bid_prices, ask_prices, depth):
    """
    Percentage price variation between first and Nth level on each side.

    Returns:
        (bid_pct, ask_pct): tuple of floats
    """
    b_slice = bid_prices[:depth]
    a_slice = ask_prices[:depth]
    bid_pct = 100 * (b_slice[-1] - b_slice[0]) / b_slice[0]
    ask_pct = 100 * (a_slice[-1] - a_slice[0]) / a_slice[0]
    return bid_pct, ask_pct


def pump_it_up(bids, asks, depth):
    """
    Volume-weighted price sum for the top `depth` levels on each side.

    Args:
        bids: array of shape (N, 2) -> [price, qty]
        asks: array of shape (N, 2) -> [price, qty]
        depth: number of levels to consider

    Returns:
        (bid_vol, ask_vol): tuple of floats
    """
    b_p = bids[:depth, 0].astype(np.float64)
    b_q = bids[:depth, 1].astype(np.float64)
    a_p = asks[:depth, 0].astype(np.float64)
    a_q = asks[:depth, 1].astype(np.float64)
    return (b_q * b_p).sum(), (a_q * a_p).sum()


def spread(bid_prices, ask_prices):
    """Percentage spread between best bid and best ask."""
    return 100 * (ask_prices[0] - bid_prices[0]) / bid_prices[0]


# ---------------------------------------------------------------------------
# Order book processing (unified — replaces 5 duplicate cheese* functions)
# ---------------------------------------------------------------------------

def process_order_book(bids, asks, timestamp, levels=None):
    """
    Process raw order book arrays into a feature string.

    This replaces cheeseBinance, cheeseOKX_Kucoin, cheeseBitstamp,
    cheeseCOIN, and cheeseBybit — which were all copies of the same logic
    differing only in how they extracted bids/asks/timestamp from the
    exchange-specific JSON.

    Args:
        bids: array-like of shape (N, 2) -> [[price, qty], ...]
        asks: array-like of shape (N, 2) -> [[price, qty], ...]
        timestamp: numeric timestamp (ms, ns, or seconds — caller decides)
        levels: depth levels to compute (default: DEFAULT_LEVELS)

    Returns:
        dict with keys:
            'timestamp': the raw timestamp passed in
            'spread': percentage spread
            'features': flat list of (bid_vol, ask_vol, bid_pct, ask_pct)
                        for each level — ready for tabular storage
            'line': pipe-delimited string of timestamp|spread|features
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    bids = np.asarray(bids, dtype=np.float64)
    asks = np.asarray(asks, dtype=np.float64)
    b_prices = bids[:, 0]
    a_prices = asks[:, 0]

    sprd = spread(b_prices, a_prices)

    # Price variation at each depth
    pct_diffs = [perc_diff(b_prices, a_prices, lvl) for lvl in levels]

    # Volume-weighted sums + price variations per level
    features = []
    parts = []
    for i, lvl in enumerate(levels):
        b_vol, a_vol = pump_it_up(bids, asks, lvl)
        b_pct, a_pct = pct_diffs[i]
        features.extend([b_vol, a_vol, b_pct, a_pct])
        parts.append(f"{b_vol}|{a_vol}|{b_pct}|{a_pct}")

    line = f"{timestamp}|{sprd}|{'|'.join(parts)}"

    return {
        'timestamp': timestamp,
        'spread': sprd,
        'features': features,
        'line': line,
    }


# ---------------------------------------------------------------------------
# Order book normalization (alternative representation)
# ---------------------------------------------------------------------------

def norm_order_book(depth_dict, levels=None):
    """
    Normalize order book prices around mid-price and compute price variations.

    Args:
        depth_dict: dict with 'bids' and 'asks' as lists of [price, qty]
        levels: depth levels for perc_diff (default: DEFAULT_LEVELS)

    Returns:
        B: normalized bid array (N, 2) -> [norm_level, qty]
        A: normalized ask array (N, 2) -> [norm_level, qty]
        price_variations: list of (bid_pct, ask_pct) per level
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    asks = np.array(depth_dict['asks'], dtype=np.float64)
    bids = np.array(depth_dict['bids'], dtype=np.float64)
    a_prices = asks[:, 0]
    b_prices = bids[:, 0]
    a_qtys = asks[:, 1]
    b_qtys = bids[:, 1]

    price_variations = [perc_diff(b_prices, a_prices, lvl) for lvl in levels]

    p_middle = (b_prices.max() + a_prices.min()) / 2
    c_prices = np.sort(np.concatenate([b_prices, a_prices]))
    centered = c_prices - p_middle
    max_abs = np.abs(centered).max()
    normalized = centered / max_abs

    ask_norm = normalized[normalized > 0]
    bid_norm = np.abs(normalized[normalized < 0][::-1])

    B = np.column_stack([bid_norm, b_qtys])
    A = np.column_stack([ask_norm, a_qtys])

    return B, A, price_variations


# ---------------------------------------------------------------------------
# Volume ratio features
# ---------------------------------------------------------------------------

def volume_ratios(df, levels=None):
    """
    Compute bid/ask volume ratios at each depth level.

    Adds columns 'rb_{level}' and 'ra_{level}' to the DataFrame.

    Args:
        df: DataFrame with columns 'volb_{level}' and 'vola_{level}'
        levels: list of depth levels (default: DEFAULT_LEVELS)

    Returns:
        DataFrame with added ratio columns
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    for lvl in levels:
        total = df[f'volb_{lvl}'] + df[f'vola_{lvl}']
        df[f'rb_{lvl}'] = df[f'volb_{lvl}'] / total
        df[f'ra_{lvl}'] = df[f'vola_{lvl}'] / total
    return df


# ---------------------------------------------------------------------------
# Heikin-Ashi transformation
# ---------------------------------------------------------------------------

def heikin_ashi(df):
    """
    Convert OHLC DataFrame to Heikin-Ashi format.

    Args:
        df: DataFrame with columns 'Open', 'High', 'Low', 'Close'

    Returns:
        DataFrame with Heikin-Ashi OHLC values
    """
    ha = pd.DataFrame(
        index=df.index,
        columns=['Open', 'High', 'Low', 'Close'],
        dtype=float,
    )
    ha['Close'] = (df['Open'] + df['High'] + df['Low'] + df['Close']) / 4

    ha.iat[0, 0] = df['Open'].iloc[0]
    for i in range(1, len(df)):
        ha.iat[i, 0] = (ha.iat[i - 1, 0] + ha.iat[i - 1, 3]) / 2

    ha['High'] = ha[['Open', 'Close']].join(df['High']).max(axis=1)
    ha['Low'] = ha[['Open', 'Close']].join(df['Low']).min(axis=1)

    return ha


# ---------------------------------------------------------------------------
# Feature vector construction
# ---------------------------------------------------------------------------

def build_feature_vector(df_merged, df_ohlc, window):
    """
    Build a flat feature vector from merged order-book + OHLC data.

    This replaces m_G5X / m_G_5X (which were identical).

    Args:
        df_merged: DataFrame with rb_*, ra_*, vb_*, va_* columns + OHLC
        df_ohlc: DataFrame with original OHLC (for price variation)
        window: number of rows (minutes) to use

    Returns:
        vector: 1-D numpy array of features
        line: comma-separated string representation
    """
    df_m = df_merged.iloc[-window:]
    df_o = df_ohlc.iloc[-window:]

    ratio_cols = [f'{side}_{lvl}' for lvl in DEFAULT_LEVELS for side in ('rb', 'ra')]
    var_cols = [f'{side}_{lvl}' for lvl in DEFAULT_LEVELS for side in ('vb', 'va')]

    price_diffs = []
    ratios_flat = []
    vars_flat = []

    for i in range(len(df_m)):
        pct = 100 * (df_o.iloc[i]['Close'] - df_o.iloc[i]['Open']) / df_o.iloc[i]['Open']
        price_diffs.append(pct)
        ratios_flat.extend(df_m[ratio_cols].iloc[i].tolist())
        vars_flat.extend(df_m[var_cols].iloc[i].tolist())

    vector = np.array(price_diffs + ratios_flat + vars_flat)
    line = ",".join(vector.astype(str))
    return vector, line


# ---------------------------------------------------------------------------
# Column name generators
# ---------------------------------------------------------------------------

def make_column_names(minutes, levels=None):
    """
    Generate column names for the full feature vector DataFrame.

    Args:
        minutes: temporal window (number of minute-bars)
        levels: depth levels (default: DEFAULT_LEVELS)

    Returns:
        list of column name strings
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    r_cols = [f'{side}_{lvl}' for lvl in levels for side in ('rb', 'ra')]
    v_cols = [f'{side}_{lvl}' for lvl in levels for side in ('vb', 'va')]

    rb_ra = [[f'{c}_{j}' for c in r_cols] for j in range(1, minutes + 1)]
    vb_va = [[f'{c}_{j}' for c in v_cols] for j in range(1, minutes + 1)]

    base = ['dtimes', 'coin', 'minuto']
    diffs = [f'diff_a_{i}' for i in range(1, minutes + 1)]

    flat = []
    for group in rb_ra + vb_va:
        flat.extend(group)

    return base + diffs + flat


def make_raw_header(levels=None):
    """
    Generate the pipe-delimited header for raw order book CSV files.

    Returns:
        header string (no trailing newline)
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    parts = []
    for lvl in levels:
        parts.append(f"volb_{lvl}|vola_{lvl}|vb_{lvl}|va_{lvl}")
    return f"dtimes|spread|{'|'.join(parts)}"


# ---------------------------------------------------------------------------
# Liquidation price calculation
# ---------------------------------------------------------------------------

def calc_liquidation_price(entry_price, leverage, side, safety_margin=0.125, coin=None):
    """
    Calculate liquidation and stop-loss prices for a leveraged position.

    Args:
        entry_price: position entry price
        leverage: leverage multiplier
        side: 'long' or 'short'
        safety_margin: fraction of distance to liquidation used as buffer (0-1)
        coin: symbol string — BTC/ETH get 0.5% commission, others 1.0%

    Returns:
        (liquidation_price, stop_loss): tuple of floats
    """
    major_coins = {'BTC', 'ETH'}
    commission = 0.5 if (coin and coin in major_coins) else 1.0
    threshold_pct = (100 / leverage) - commission

    if side == 'long':
        remaining_pct = (100 - threshold_pct) / 100
        liq_price = entry_price * remaining_pct
        buffer = (entry_price - liq_price) * (1 - safety_margin)
        stop_loss = liq_price + buffer
    elif side == 'short':
        remaining_pct = (100 + threshold_pct) / 100
        liq_price = entry_price * remaining_pct
        buffer = (liq_price - entry_price) * (1 - safety_margin)
        stop_loss = liq_price - buffer
    else:
        raise ValueError(f"side must be 'long' or 'short', got '{side}'")

    return liq_price, stop_loss


# ---------------------------------------------------------------------------
# Minute-level order book aggregation
# ---------------------------------------------------------------------------

def aggregate_order_book_by_minute(timestamp_ms, line, state):
    """
    Aggregate order book snapshots into per-minute blocks.

    Replaces dict_data(). Accumulates volume sums and variation means
    per minute key.

    Args:
        timestamp_ms: millisecond timestamp from exchange
        line: pipe-delimited feature string (without header)
        state: mutable dict tracking accumulation. Initialize as:
            {'minus': {}, 'plus': {}, 'all': [], 'all2': [], 'tts': []}

    Returns:
        state (mutated in place)
    """
    arr = np.array(line.split("|"), dtype=np.float64).reshape(-1, 4)
    vol_data = arr[:, :2].flatten().tolist()
    var_data = arr[:, 2:].flatten().tolist()

    date_utc, date_local = _timestamp_to_minute_keys(timestamp_ms)

    if date_local not in state['minus']:
        state['all'].append([vol_data])
        state['all2'].append([var_data])
        state['minus'][date_local] = vol_data
        state['plus'][date_local] = var_data
        state['tts'].append(timestamp_ms)
    else:
        state['all'][-1].append(vol_data)
        state['all2'][-1].append(var_data)
        state['minus'][date_local] = np.sum(state['all'][-1], axis=0).tolist()
        state['plus'][date_local] = np.mean(state['all2'][-1], axis=0).tolist()
        state['tts'].append(timestamp_ms)

    return state


def _timestamp_to_minute_keys(ms_timestamp):
    """Convert millisecond timestamp to UTC and local (UTC-5) minute strings."""
    import datetime
    dt_utc = datetime.datetime.utcfromtimestamp(ms_timestamp / 1000.0)
    dt_local = dt_utc - datetime.timedelta(hours=5)
    fmt = "%Y-%m-%d %H:%M:00"
    return dt_utc.strftime(fmt), dt_local.strftime(fmt)


# ---------------------------------------------------------------------------
# Weighted average helper
# ---------------------------------------------------------------------------

def weighted_average(values):
    """
    Linearly-weighted average where later values weigh more.

    Args:
        values: list or 1-D array of numbers

    Returns:
        float: weighted average
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    weights = np.linspace(0, 1, n + 2)[1:-1]
    weights /= weights.sum()
    return (arr * weights).sum()
