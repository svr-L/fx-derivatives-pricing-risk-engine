"""FX options on top of ``fi_pricing``: market, dates, smiles, barriers and touches."""

from .barriers import (
    BarrierResult,
    FxBarrierOption,
    FxTouchOption,
    Greeks,
    TouchResult,
    barrier_greeks,
    barrier_price,
    black_scholes_barrier,
    black_scholes_touch,
    no_touch_price,
    one_touch_price,
    touch_greeks,
    touch_probability,
    vanilla_price,
)
from .black import black_implied_vol, black_price, black_vega
from .calendars import (
    HolidayCalendar,
    JointCalendar,
    Target,
    UnitedStatesSettlement,
    currency_calendar,
    register_currency_calendar,
)
from .conventions import FxPair, Tenor
from .delta import atm_strike, delta_from_strike, premium_adjusted_peak, strike_from_delta
from .market import (
    CurrencyCurves,
    FxForwardCurve,
    FxMarket,
    FxSwapQuote,
    ImpliedCurveResult,
    implied_curve_from_swap_points,
)
from .model_risk import ExoticQuality, FxModelQuality, SliceQuality, inspect_model_quality
from .options import FxVanilla, GarmanKohlhagenResult, garman_kohlhagen
from .risk import (
    FxPosition,
    FxRiskEngine,
    FxRiskReport,
    PnlExplain,
    QuoteKey,
    QuoteSensitivity,
    RateSensitivity,
)
from .smile import (
    CalendarViolation,
    DeltaQuotes,
    FxSmile,
    FxVolSurface,
    SabrSmile,
    Smile,
    SmileCalibration,
    SmileConvention,
    SmilePoint,
    SurfaceSmile,
    calibrate_smile,
)
from .vanna_volga import (
    FxVannaVolgaResult,
    HedgeDiagnostics,
    VannaVolgaPillars,
    VannaVolgaResult,
    hedge_diagnostics,
    vanna_volga_barrier,
    vanna_volga_barrier_price,
    vanna_volga_touch,
    vanna_volga_touch_price,
    vanna_volga_vol,
)

__version__ = "0.3.0"

__all__ = [
    "BarrierResult", "CalendarViolation", "CurrencyCurves", "DeltaQuotes", "FxBarrierOption",
    "FxForwardCurve", "FxMarket", "FxPair", "FxSmile", "FxSwapQuote", "FxTouchOption",
    "FxVannaVolgaResult", "FxVanilla", "FxVolSurface", "GarmanKohlhagenResult", "Greeks",
    "HolidayCalendar", "ImpliedCurveResult", "JointCalendar", "SabrSmile", "Smile",
    "SmileCalibration", "SmileConvention", "SmilePoint", "SurfaceSmile", "Target", "Tenor",
    "TouchResult", "UnitedStatesSettlement", "VannaVolgaPillars", "VannaVolgaResult",
    "atm_strike", "barrier_greeks", "barrier_price", "black_implied_vol", "black_price",
    "black_scholes_barrier", "black_scholes_touch", "black_vega", "calibrate_smile",
    "currency_calendar", "delta_from_strike", "garman_kohlhagen",
    "implied_curve_from_swap_points", "no_touch_price", "one_touch_price",
    "premium_adjusted_peak", "register_currency_calendar", "strike_from_delta",
    "touch_greeks", "touch_probability", "vanilla_price", "vanna_volga_barrier",
    "vanna_volga_barrier_price", "vanna_volga_touch", "vanna_volga_touch_price",
    "vanna_volga_vol", "FxPosition", "FxRiskEngine", "FxRiskReport", "PnlExplain",
    "QuoteKey", "QuoteSensitivity", "RateSensitivity", "ExoticQuality",
    "FxModelQuality", "SliceQuality", "inspect_model_quality", "HedgeDiagnostics",
    "hedge_diagnostics",
]
