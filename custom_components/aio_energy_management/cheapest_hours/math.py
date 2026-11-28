"""Math functions for cheapest hours."""

from dataclasses import dataclass
from datetime import timedelta
import logging
import math

import homeassistant.util.dt as dt_util

from ..enums import HourPriceType
from ..exceptions import InvalidInput, ValueNotFound
from ..models.hour_price import HourPrice

_LOGGER = logging.getLogger(__name__)

MAX_PRICE_VALUE = 99999.9
MIN_PRICE_VALUE = -99999.9

# Guards against floating point noise when comparing against min price + delta,
# e.g. -0.15 + 0.03 must still include a slot priced exactly -0.12.
PRICE_DELTA_TOLERANCE = 1e-9


@dataclass
class _SolverConfig:
    """Normalized solver configuration with all precedence rules applied."""

    number_of_slots: int
    max_extra_slots: int
    min_block: int
    max_block: int | None
    inversed: bool
    price_limit: float | None
    flexible_limit: float | None


def calculate_cheapest_hours(
    today: list,
    tomorrow: list,
    number_of_slots: int,
    starting_today: bool,
    first_hour: int,
    last_hour: int,
    sequential: bool = False,
    inversed: bool = False,
    price_limit: float | None = None,
    mtu: int = 60,
    max_number_of_slots: int | None = None,
    flexible_price_limit: float | None = None,
    max_price_delta: float | None = None,
    min_seq_slots: int = 1,
    number_of_blocks: int | None = None,
) -> tuple[dict, bool]:
    """Calculate cheapest (or most expensive when ``inversed``) hours.

    Single solver for both sensor types:

    * ``sequential=True`` selects one contiguous block of ``number_of_slots``
      and grows it at its edges with flexible slots. The result is always a
      single contiguous block.
    * ``sequential=False`` selects ``number_of_slots`` slots, either as
      individual slots or as contiguous blocks of ``min_block``..``max_block``
      slots (derived from ``min_seq_slots``/``number_of_blocks``), optionally
      extended with flexible slots under the same block rules.

    The regular ``price_limit`` applies to the mean price of the base block on
    sequential sensors (all-or-nothing) and to every selected slot
    individually on non-sequential sensors.

    Flexible slots (``max_number_of_slots`` plus ``flexible_price_limit`` or
    ``max_price_delta``) extend the base selection. The ``number_of_slots``
    best-priced slots of the search window form the base and are never bound
    by the flexible limit; every additional slot must individually satisfy it.
    Block constraints apply to base and flexible slots alike, so flexible
    slots can never violate ``min_seq_slots`` or ``number_of_blocks``.
    """
    if (
        _is_cheapest_hours_input_valid(
            number_of_slots,
            starting_today,
            first_hour,
            last_hour,
            mtu,
            max_number_of_slots,
        )
        is False
    ):
        _LOGGER.error("Invalid configuration for cheapest hours sensor")
        raise InvalidInput

    prices, has_tomorrow, starting, ending = _prepare_window(
        today, tomorrow, starting_today, first_hour, last_hour, mtu
    )

    config = _resolve_constraints(
        number_of_slots=number_of_slots,
        max_number_of_slots=max_number_of_slots,
        flexible_price_limit=flexible_price_limit,
        max_price_delta=max_price_delta,
        min_seq_slots=min_seq_slots,
        number_of_blocks=number_of_blocks,
        window_prices=prices[starting:ending],
        inversed=inversed,
        price_limit=price_limit,
        sequential=sequential,
    )

    if sequential:
        slots = _solve_sequential(prices, starting, ending, config)
    else:
        slots = _solve_non_sequential(prices, starting, ending, config)

    return (_build_result(prices, slots, mtu), not has_tomorrow)


def calculate_sequential_cheapest_hours(
    today: list,
    tomorrow: list,
    number_of_slots: int,
    starting_today: bool,
    first_hour: int,
    last_hour: int,
    inversed: bool = False,
    price_limit: float | None = None,
    mtu: int = 60,
    max_number_of_slots: int | None = None,
    flexible_price_limit: float | None = None,
    max_price_delta: float | None = None,
) -> tuple[dict, bool]:
    """Calculate sequential cheapest hours. See ``calculate_cheapest_hours``."""
    return calculate_cheapest_hours(
        today,
        tomorrow,
        number_of_slots,
        starting_today,
        first_hour,
        last_hour,
        sequential=True,
        inversed=inversed,
        price_limit=price_limit,
        mtu=mtu,
        max_number_of_slots=max_number_of_slots,
        flexible_price_limit=flexible_price_limit,
        max_price_delta=max_price_delta,
    )


def calculate_non_sequential_cheapest_hours(
    today: list,
    tomorrow: list,
    number_of_slots: int,
    starting_today: bool,
    first_hour: int,
    last_hour: int,
    inversed: bool = False,
    price_limit: float | None = None,
    mtu: int = 60,
    max_number_of_slots: int | None = None,
    flexible_price_limit: float | None = None,
    min_seq_slots: int = 1,
    number_of_blocks: int | None = None,
    max_price_delta: float | None = None,
) -> tuple[dict, bool]:
    """Calculate non-sequential cheapest hours. See ``calculate_cheapest_hours``."""
    return calculate_cheapest_hours(
        today,
        tomorrow,
        number_of_slots,
        starting_today,
        first_hour,
        last_hour,
        sequential=False,
        inversed=inversed,
        price_limit=price_limit,
        mtu=mtu,
        max_number_of_slots=max_number_of_slots,
        flexible_price_limit=flexible_price_limit,
        max_price_delta=max_price_delta,
        min_seq_slots=min_seq_slots,
        number_of_blocks=number_of_blocks,
    )


def _prepare_window(
    today: list,
    tomorrow: list,
    starting_today: bool,
    first_hour: int,
    last_hour: int,
    mtu: int,
) -> tuple[list[float], bool, int, int]:
    """Combine, validate and window the price data.

    Returns the full price array, whether tomorrow's data is usable and the
    search window as ``[starting, ending)`` slot indexes (already scaled to
    the MTU). Raises ``ValueNotFound`` when no calculation is possible.
    """
    td = _check_day_light_savings(today, mtu=mtu)
    if not _is_valid_data_length(td, mtu):
        _LOGGER.error(
            "Today's data provided for calculation has invalid amount of values"
        )
        raise ValueNotFound

    has_tomorrow = False
    tm = []
    if tomorrow:
        try:
            tm_temp = _check_day_light_savings(tomorrow, mtu=mtu)
            if _is_valid_data_length(tm_temp, mtu):
                tm = tm_temp
                has_tomorrow = True
        except Exception:
            _LOGGER.debug(
                "Tomorrow's data is invalid or empty. Proceeding with today's data only"
            )

    prices = [item.value for item in td] + [item.value for item in tm]

    starting = first_hour
    if not starting_today and has_tomorrow:
        starting = first_hour + 24

    if first_hour > last_hour and not has_tomorrow:
        _LOGGER.debug(
            "Overnight window (first_hour=%s to last_hour=%s) crosses midnight, but tomorrow's prices are not available yet. "
            "Skipping calculation to preserve current calendar events",
            first_hour,
            last_hour,
        )
        raise ValueNotFound

    ending = last_hour + 1 + (24 if has_tomorrow else 0)

    if starting >= ending:
        _LOGGER.warning(
            "No valid hours to check in the current window (possibly overnight window without tomorrow's prices yet)"
        )
        raise ValueNotFound

    if mtu == 15:
        starting = starting * 4
        ending = ending * 4

    return (prices, has_tomorrow, starting, ending)


def _resolve_constraints(
    number_of_slots: int,
    max_number_of_slots: int | None,
    flexible_price_limit: float | None,
    max_price_delta: float | None,
    min_seq_slots: int,
    number_of_blocks: int | None,
    window_prices: list[float],
    inversed: bool,
    price_limit: float | None,
    sequential: bool,
) -> _SolverConfig:
    """Resolve all parameter interactions into a conflict-free configuration."""
    if max_number_of_slots is not None and max_number_of_slots < number_of_slots:
        _LOGGER.warning(
            "max_number_of_slots (%s) is less than number_of_slots (%s), "
            "using %s as max_number_of_slots",
            max_number_of_slots,
            number_of_slots,
            number_of_slots,
        )
        max_number_of_slots = number_of_slots

    if sequential and (min_seq_slots > 1 or number_of_blocks):
        _LOGGER.debug(
            "min_seq_slots and number_of_blocks are ignored for sequential sensors"
        )
        min_seq_slots = 1
        number_of_blocks = None

    if flexible_price_limit is not None and max_price_delta is not None:
        _LOGGER.debug(
            "Both flexible_price_limit and max_price_delta were provided. "
            "flexible_price_limit takes precedence."
        )

    flexible_limit = _get_flexible_limit(
        window_prices, flexible_price_limit, max_price_delta, inversed
    )

    max_extra_slots = 0
    if max_number_of_slots is not None and flexible_limit is not None:
        max_extra_slots = max_number_of_slots - number_of_slots

    min_block = 1
    max_block = None
    if number_of_blocks and number_of_blocks > 0:
        total = number_of_slots + max_extra_slots
        effective_blocks = min(number_of_blocks, total)
        min_block = max(1, total // effective_blocks)
        max_block = max(min_block, math.ceil(total / effective_blocks))
    elif min_seq_slots > 1:
        min_block = min_seq_slots

    return _SolverConfig(
        number_of_slots=number_of_slots,
        max_extra_slots=max_extra_slots,
        min_block=min_block,
        max_block=max_block,
        inversed=inversed,
        price_limit=price_limit,
        flexible_limit=flexible_limit,
    )


def _solve_sequential(
    prices: list[float],
    starting: int,
    ending: int,
    config: _SolverConfig,
) -> list[int]:
    """Select a single contiguous block, optionally grown with flexible slots.

    Returns the selected price indexes, or an empty list when the base block
    mean violates ``price_limit``.
    """
    number_of_slots = config.number_of_slots

    if (starting + number_of_slots) > ending:
        _LOGGER.warning(
            "The search window is too small for the requested number of sequential slots (e.g. overnight window capped to today's end)"
        )
        raise ValueNotFound

    mult = -1 if config.inversed else 1
    best_start = starting
    best_sum = sum(prices[starting : starting + number_of_slots]) * mult
    for start in range(starting + 1, ending - number_of_slots + 1):
        block_sum = sum(prices[start : start + number_of_slots]) * mult
        if block_sum < best_sum:
            best_sum = block_sum
            best_start = start

    mean_price = best_sum * mult / number_of_slots
    if config.price_limit is not None and (
        mean_price < config.price_limit
        if config.inversed
        else mean_price > config.price_limit
    ):
        return []

    start, end = best_start, best_start + number_of_slots
    if config.max_extra_slots > 0 and config.flexible_limit is not None:
        start, end = _extend_sequential_block(
            prices,
            start,
            end,
            starting,
            ending,
            config.max_extra_slots,
            config.flexible_limit,
            config.inversed,
        )
    return list(range(start, end))


def _extend_sequential_block(
    prices: list[float],
    start: int,
    end: int,
    window_start: int,
    window_end: int,
    max_extra: int,
    limit: float,
    inversed: bool,
) -> tuple[int, int]:
    """Grow the block [start, end) with the best neighbouring slot while within limit.

    The block never grows beyond [window_start, window_end). On equal prices the
    earlier (left) slot is preferred.
    """
    mult = -1 if inversed else 1
    for _ in range(max_extra):
        candidates = []
        if start > window_start:
            candidates.append((prices[start - 1] * mult, 0))
        if end < window_end:
            candidates.append((prices[end] * mult, 1))
        if not candidates:
            break

        score, side = min(candidates)
        if score > limit * mult:
            # The best neighbour exceeds the limit, so the other one does too.
            break
        if side == 0:
            start -= 1
        else:
            end += 1
    return (start, end)


def _solve_non_sequential(
    prices: list[float],
    starting: int,
    ending: int,
    config: _SolverConfig,
) -> list[int]:
    """Select slots via dynamic programming over contiguous blocks.

    The DP walks the search window chronologically. Every state is
    (slot index, slots selected so far); a transition either skips the current
    slot or places a block of ``min_block``..``max_block`` slots followed by a
    mandatory gap, so blocks never merge. ``price_limit`` makes slots
    ineligible everywhere. Flexible slots may only extend the base quota: the
    ``number_of_slots`` best-priced slots of the window are exempt from the
    flexible limit, every other selected slot must satisfy it.

    Among all feasible selections it picks the largest number of slots (the
    base quota first, then as many flexible slots as possible) and, for that
    count, the cheapest (most expensive when ``inversed``) combination.
    """
    window = prices[starting:ending]
    n = len(window)
    mult = -1 if config.inversed else 1
    quota = config.number_of_slots
    max_total = min(quota + config.max_extra_slots, n)

    # The quota best-priced slots of the window are the base: they are exempt
    # from the flexible limit. Every other selected slot must satisfy it, on
    # top of the regular price_limit which binds every selected slot.
    eligible = _price_within(window, config.price_limit, config.inversed)
    flex_ok = _price_within(window, config.flexible_limit, config.inversed)
    exempt = [False] * n
    for idx in sorted(range(n), key=lambda i: (window[i] * mult, i))[:quota]:
        exempt[idx] = True
    allowed = [
        elig and (flex or exc) for elig, flex, exc in zip(eligible, flex_ok, exempt)
    ]

    # run_allowed[i]: consecutive allowed slots starting at i, for O(1) block
    # feasibility checks.
    run_allowed = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        run_allowed[i] = run_allowed[i + 1] + 1 if allowed[i] else 0

    prefix = [0.0]
    for price in window:
        prefix.append(prefix[-1] + price * mult)

    INF = float("inf")
    min_block = max(1, config.min_block)
    max_block = config.max_block if config.max_block is not None else n

    # dp[i][k]: cheapest way to select k more slots from slots i..n-1, given
    # slot i-1 is not selected (or i == 0). The value is a (cost, indexes)
    # pair compared lexicographically, so equal-cost selections resolve to
    # the earliest slots (matching the legacy stable price-sort tie-break).
    dp: list[list[tuple[float, tuple[int, ...]]]] = [
        [(INF, ())] * (max_total + 1) for _ in range(n + 1)
    ]
    dp[n][0] = (0.0, ())

    for i in range(n - 1, -1, -1):
        for k in range(max_total + 1):
            best = dp[i + 1][k]  # skip slot i

            # Start a block of ``length`` slots at i (over allowed slots only),
            # followed by a mandatory gap so blocks never merge.
            for length in range(
                min_block, min(max_block, k, run_allowed[i]) + 1
            ):
                rest_cost, rest_indexes = dp[min(i + length + 1, n)][k - length]
                if rest_cost == INF:
                    continue
                cost = prefix[i + length] - prefix[i] + rest_cost
                candidate = (
                    cost,
                    tuple(range(i, i + length)) + rest_indexes,
                )
                if candidate < best:
                    best = candidate

            dp[i][k] = best

    best_k = max((k for k in range(max_total + 1) if dp[0][k][0] < INF), default=0)

    if best_k == 0:
        # Constraints cannot be satisfied (e.g. number_of_slots < min_block):
        # fall back to the cheapest allowed slots, in chronological order.
        candidates = [i for i in range(n) if allowed[i]]
        candidates.sort(key=lambda i: window[i] * mult)
        return [starting + i for i in sorted(candidates[:quota])]

    return [starting + idx for idx in sorted(dp[0][best_k][1])]


def _build_result(
    prices: list[float],
    slots: list[int],
    mtu: int,
) -> dict:
    """Build the final data dictionary from selected price indexes."""
    fd: dict = {"extra": {}}

    step = timedelta(minutes=mtu)
    day_start = dt_util.start_of_local_day()
    data = [
        {
            "start": day_start + step * idx,
            "end": day_start + step * (idx + 1),
            "price": prices[idx],
        }
        for idx in sorted(slots)
    ]

    fd["extra"]["mean_price"] = _get_average(data)
    fd["extra"]["max_price"] = _get_max(data)
    fd["extra"]["min_price"] = _get_min(data)

    merged: list = []
    for item in data:
        if merged and merged[-1]["end"] == item["start"]:
            merged[-1] = {"start": merged[-1]["start"], "end": item["end"]}
        else:
            merged.append({"start": item["start"], "end": item["end"]})

    fd["list"] = merged
    return fd


def _get_flexible_limit(
    prices: list[float],
    flexible_price_limit: float | None,
    max_price_delta: float | None,
    inversed: bool,
) -> float | None:
    """Return the price limit for flexible slots.

    A fixed ``flexible_price_limit`` takes precedence. Otherwise the limit is
    derived from the best price in ``prices``: cheapest price + ``max_price_delta``
    (most expensive price - delta when ``inversed``).
    """
    if flexible_price_limit is not None:
        return flexible_price_limit
    if max_price_delta is not None and prices:
        if inversed:
            return max(prices) - max_price_delta - PRICE_DELTA_TOLERANCE
        return min(prices) + max_price_delta + PRICE_DELTA_TOLERANCE
    return None


def _price_within(
    prices: list[float], limit: float | None, inversed: bool
) -> list[bool]:
    """Per-slot predicate for a price limit (all slots pass when limit is None)."""
    if limit is None:
        return [True] * len(prices)
    if inversed:
        return [price >= limit for price in prices]
    return [price <= limit for price in prices]


def _get_average(data: list) -> float | None:
    if len(data) == 0:
        return None
    total = sum(item["price"] for item in data)
    return total / len(data)


def _get_max(data: list) -> float | None:
    if len(data) == 0:
        return None
    return max(item["price"] for item in data)


def _get_min(data: list) -> float | None:
    if len(data) == 0:
        return None
    return min(item["price"] for item in data)


def _is_cheapest_hours_input_valid(
    number_of_slots: int,
    starting_today: bool,
    first_hour: int,
    last_hour: int,
    mtu: int,
    max_number_of_slots: int | None = None,
) -> bool:
    if starting_today is False:
        if last_hour < first_hour:
            return False
    if starting_today is True:
        if first_hour < last_hour:
            return False

    cap = 96 if mtu == 15 else 24
    if number_of_slots > cap:
        return False
    if max_number_of_slots is not None and max_number_of_slots > cap:
        return False
    return True


def _check_day_light_savings(
    hours: list, inversed: bool = False, mtu: int = 60
) -> list:
    # mtu 15: two DST scenarios exist for 15-min data with 92 items:
    # 1. Data has a UTC gap (e.g. 03:00-03:45 UTC missing) → _add_missing_hour
    #    detects it and inserts 4 items at the correct position.
    # 2. Nord Pool Official delivers UTC-aligned data with NO gap (the 23-hour
    #    day simply has 92 consecutive items). _add_missing_hour finds nothing
    #    so we insert at the local wall-clock DST gap instead.
    if mtu == 15:
        if len(hours) == 92:
            result = _add_missing_hour(hours, inversed, mtu=mtu)
            if (
                len(result) == 92
                and hours
                and hours[0].type == HourPriceType.NORDPOOL_OFFICIAL
            ):
                return _insert_at_local_dst_gap(result, count=4, inversed=inversed)
            return result
        if len(hours) == 100:
            return _remove_duplicate_starts(hours)
        return hours

    # mtu 60: same two-scenario pattern as mtu=15 for Nord Pool Official data.
    # 1. Data has a detectable 2-hour UTC gap → _add_missing_hour handles it.
    # 2. UTC-aligned data (NORDPOOL_OFFICIAL) has no gap; 23-hour DST day gives
    #    23 consecutive items. Fall back to local wall-clock gap insertion.
    if len(hours) == 23:
        result = _add_missing_hour(hours, inversed, mtu=mtu)
        if (
            len(result) == 23
            and hours
            and hours[0].type == HourPriceType.NORDPOOL_OFFICIAL
        ):
            return _insert_at_local_dst_gap(result, count=1, inversed=inversed, mtu=mtu)
        return result
    if len(hours) == 25:
        return _remove_duplicate_starts(hours)
    return hours


def _is_valid_data_length(hours: list, mtu: int) -> bool:
    if mtu == 15:
        if len(hours) != 96:
            return False
    elif len(hours) != 24:  # mtu = 60
        return False
    return True


def _add_missing_hour(hours: list, inversed: bool, mtu: int = 60) -> list:
    """Add missing hour when turning to summer time. The new hour added has the value of max or min depending of inversed state."""
    # Find the missing entry's index by checking time difference.

    missing_indexes = []
    # missing_index = -1
    for i in range(len(hours) - 1):
        time_diff = hours[i + 1].start - hours[i].start
        time_diff_hours = time_diff.total_seconds() / 3600.0

        if mtu == 15:
            if time_diff_hours >= 1.25:
                missing_indexes.extend([i - 3, i - 2, i - 1, i])
                break
        elif time_diff_hours >= 2:
            # Missing one index
            missing_indexes.append(i + 1)
            break

    if len(missing_indexes) == 0:
        return hours  # No missing entry found

    # Create the missing entries
    for i in missing_indexes:
        delta = timedelta(hours=1)
        if mtu == 15:
            delta = timedelta(minutes=15, hours=1)
        missing_start_time = hours[i - 1].start + delta

        if inversed:
            missing_value = MIN_PRICE_VALUE
        else:
            missing_value = MAX_PRICE_VALUE

        # Insert the missing entries into the data
        if mtu == 15:
            hours.insert(
                i + 4, HourPrice(value=missing_value, start=missing_start_time)
            )
        else:
            hours.insert(i, HourPrice(value=missing_value, start=missing_start_time))

    return hours


def _insert_at_local_dst_gap(
    hours: list, count: int, inversed: bool, mtu: int = 15
) -> list:
    """Insert synthetic slots at the DST spring-forward gap in local wall-clock time.

    Used for NORDPOOL_OFFICIAL data where consecutive UTC entries at a DST
    spring-forward transition have no UTC gap but a local wall-clock gap.
    We detect the gap by comparing naive local hour×60+minute values; a jump
    of more than 60 minutes indicates the spring-forward point.
    The `mtu` parameter controls the time step for synthetic entry timestamps
    (15 minutes for 15-min data, 60 minutes for hourly data).
    """
    value = MIN_PRICE_VALUE if inversed else MAX_PRICE_VALUE
    prev_local_minutes: int | None = None
    for i in range(len(hours)):
        local_dt = dt_util.as_local(hours[i].start)
        local_minutes = local_dt.hour * 60 + local_dt.minute
        if prev_local_minutes is not None and local_minutes > prev_local_minutes + 60:
            # Found the spring-forward gap: insert count synthetic items here.
            insert_start = hours[i - 1].start + timedelta(minutes=mtu)
            for k in range(count):
                hours.insert(
                    i + k,
                    HourPrice(
                        value=value, start=insert_start + timedelta(minutes=k * mtu)
                    ),
                )
            return hours
        prev_local_minutes = local_minutes
    # Fallback: no gap found — pad at end.
    for _ in range(count):
        hours.append(
            HourPrice(value=value, start=hours[-1].start + timedelta(minutes=mtu))
        )
    return hours


def _remove_duplicate_starts(hours: list) -> list:
    """Remove duplicate hour when turning to winter time. Hour removed is the latter item."""
    seen_starts = set()
    result = []

    for item in hours:
        # Official prices have distinct UTC instants for the repeated local hour.
        # Other sources may already provide identical start timestamps.
        start = (
            dt_util.as_local(item.start).replace(tzinfo=None)
            if item.type == HourPriceType.NORDPOOL_OFFICIAL
            else item.start
        )
        if start not in seen_starts:
            result.append(item)
            seen_starts.add(start)

    return result
