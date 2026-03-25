from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from cryptobot.data.binance_futures import (
    download_funding_rate,
    download_global_long_short_ratio,
    download_open_interest_hist,
    download_taker_long_short_ratio,
)
from cryptobot.data.binance_spot import (
    check_continuity_gaps,
    download_spot_klines,
    load_spot_klines,
    log_continuity_gaps,
    repair_spot_gaps,
)
from cryptobot.data.cftc_cot import download_cftc_tff_futures_only
from cryptobot.data.crypto_market_data import download_crypto_market_data
from cryptobot.data.http import HttpClient, HttpConfig
from cryptobot.data.macro_fred import download_fred_series
from cryptobot.data.onchain import download_blockchain_com_chart
from cryptobot.data.sentiment_fng import download_fear_greed_index
from cryptobot.features.build_features import build_features
from cryptobot.predictor import predict_next
from cryptobot.utils import ensure_dir, parse_utc_date, utc_now


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    interval = interval.strip().lower()
    if interval.endswith("m"):
        return pd.Timedelta(minutes=int(interval[:-1]))
    if interval.endswith("h"):
        return pd.Timedelta(hours=int(interval[:-1]))
    if interval.endswith("d"):
        return pd.Timedelta(days=int(interval[:-1]))
    raise ValueError(f"Unsupported interval: {interval}")


def _spot_file_is_fresh(path: Path, interval: str, tolerance_steps: int = 2) -> bool:
    if not path.exists():
        return False
    try:
        df = load_spot_klines(path)
        if df.empty or "open_time_ms" not in df.columns:
            return False
        td = interval_to_timedelta(interval)
        last_close = pd.to_datetime(df["open_time_ms"].max(), unit="ms", utc=True) + td
        return (utc_now() - last_close) <= td * int(max(1, tolerance_steps))
    except Exception:
        return False


def _file_ts_is_fresh(
    path: Path,
    ts_col: str,
    interval: str,
    tolerance_steps: int = 2,
    unit: str = "ms",
) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path, compression="gzip" if str(path).endswith(".gz") else None, usecols=[ts_col])
        if df.empty:
            return False
        if unit == "ms":
            last_ts = pd.to_datetime(df[ts_col].max(), unit="ms", utc=True)
        else:
            last_ts = pd.to_datetime(df[ts_col].max(), utc=True)
        td = interval_to_timedelta(interval)
        return (utc_now() - last_ts) <= td * int(max(1, tolerance_steps))
    except Exception:
        return False


def download_data(cfg: Dict[str, Any], logger=None, force_download: bool = False, repair_gaps: bool = False) -> None:
    data_dir = Path(cfg["paths"]["data_dir"])
    raw_spot = ensure_dir(data_dir / "raw" / "spot")
    raw_der = ensure_dir(data_dir / "raw" / "derivatives")
    raw_onchain = ensure_dir(data_dir / "raw" / "onchain")
    raw_macro = ensure_dir(data_dir / "raw" / "macro")
    raw_sentiment = ensure_dir(data_dir / "raw" / "sentiment")
    raw_cmd = ensure_dir(data_dir / "raw" / "cmd")
    raw_cftc = ensure_dir(data_dir / "raw" / "cftc")

    symbol = cfg["data"]["symbol"]
    interval = cfg["data"]["interval"]
    tolerance_steps = int(cfg["download"].get("freshness_tolerance_steps", 2))

    start_ts = parse_utc_date(cfg["data"].get("start_date_utc")) or pd.Timestamp("2019-01-01", tz="UTC")
    end_ts = parse_utc_date(cfg["data"].get("end_date_utc")) or utc_now()

    http_cfg = HttpConfig(**cfg["download"]["http"])
    client = HttpClient(http_cfg)

    spot_cfg = cfg["download"]["binance_spot"]
    spot_out = raw_spot / f"{symbol}_{interval}.csv.gz"
    main_fresh = _spot_file_is_fresh(spot_out, interval, tolerance_steps=tolerance_steps)
    if force_download or not main_fresh:
        try:
            download_spot_klines(
                client=client,
                base_url=spot_cfg["base_url"],
                endpoint=spot_cfg["klines_endpoint"],
                symbol=symbol,
                interval=interval,
                start_ts=start_ts,
                end_ts=end_ts,
                out_path=spot_out,
                limit=int(spot_cfg.get("limit", 1000)),
                logger=logger,
            )
        except Exception as e:
            if spot_out.exists():
                if logger:
                    logger.warning(f"Spot download failed, using existing file {spot_out}: {e}")
            else:
                raise
    elif logger:
        logger.info(f"Resume: spot data is fresh, skipping download -> {spot_out}")

    try:
        spot_df = load_spot_klines(spot_out)
        gaps = check_continuity_gaps(spot_df, interval)
        if gaps:
            if logger:
                log_continuity_gaps(gaps, logger=logger, max_items=10)
            if repair_gaps:
                if logger:
                    logger.info("Repair-gaps enabled: attempting targeted gap download")
                repair_spot_gaps(
                    client=client,
                    base_url=spot_cfg["base_url"],
                    endpoint=spot_cfg["klines_endpoint"],
                    symbol=symbol,
                    interval=interval,
                    out_path=spot_out,
                    gaps=gaps,
                    limit=int(spot_cfg.get("limit", 1000)),
                    max_gaps=int(cfg["download"].get("repair_max_gaps", 10)),
                    logger=logger,
                )
        elif logger:
            logger.info("Spot continuity: no gaps detected")
    except Exception as e:
        if logger:
            logger.warning(f"Continuity check failed: {e}")

    cross_cfg = cfg["download"].get("cross_asset", {})
    if bool(cross_cfg.get("enabled", False)):
        for sym in cross_cfg.get("symbols", []):
            out = raw_spot / f"{sym}_{interval}.csv.gz"
            fresh = _spot_file_is_fresh(out, interval, tolerance_steps=tolerance_steps)
            if force_download or not fresh:
                try:
                    download_spot_klines(
                        client=client,
                        base_url=spot_cfg["base_url"],
                        endpoint=spot_cfg["klines_endpoint"],
                        symbol=sym,
                        interval=interval,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        out_path=out,
                        limit=int(spot_cfg.get("limit", 1000)),
                        logger=logger,
                    )
                except Exception as e:
                    if logger:
                        if out.exists():
                            logger.warning(f"Cross-asset download failed, using existing file {out}: {e}")
                        else:
                            logger.warning(f"Cross-asset download failed and no local file {out}: {e}")
            elif logger:
                logger.info(f"Resume: cross-asset data fresh, skipping -> {out}")

    fut_cfg = cfg["download"].get("binance_futures", {})
    if bool(fut_cfg.get("enabled", False)) and cfg["features"]["feature_groups"].get("derivatives", {}).get("enabled", False):
        if logger:
            logger.info("Binance futures public series download/update")
        try:
            p = raw_der / f"funding_{symbol}.csv.gz"
            if force_download or not _file_ts_is_fresh(p, "fundingTime", interval, tolerance_steps=tolerance_steps, unit="ms"):
                download_funding_rate(client, fut_cfg, symbol, start_ts, end_ts, p, logger=logger)
            elif logger:
                logger.info(f"Resume: funding is fresh, skipping -> {p}")
        except Exception as e:
            if logger:
                logger.warning(f"Funding download failed: {e}")
        try:
            p = raw_der / f"open_interest_{symbol}.csv.gz"
            if force_download or not _file_ts_is_fresh(p, "timestamp", interval, tolerance_steps=tolerance_steps, unit="ms"):
                download_open_interest_hist(client, fut_cfg, symbol, start_ts, end_ts, p, logger=logger)
            elif logger:
                logger.info(f"Resume: open_interest is fresh, skipping -> {p}")
        except Exception as e:
            if logger:
                logger.warning(f"Open interest download failed: {e}")
        try:
            p = raw_der / f"glsr_{symbol}.csv.gz"
            if force_download or not _file_ts_is_fresh(p, "timestamp", interval, tolerance_steps=tolerance_steps, unit="ms"):
                download_global_long_short_ratio(client, fut_cfg, symbol, start_ts, end_ts, p, logger=logger)
            elif logger:
                logger.info(f"Resume: glsr is fresh, skipping -> {p}")
        except Exception as e:
            if logger:
                logger.warning(f"Global long/short ratio download failed: {e}")
        try:
            p = raw_der / f"tlsr_{symbol}.csv.gz"
            if force_download or not _file_ts_is_fresh(p, "timestamp", interval, tolerance_steps=tolerance_steps, unit="ms"):
                download_taker_long_short_ratio(client, fut_cfg, symbol, start_ts, end_ts, p, logger=logger)
            elif logger:
                logger.info(f"Resume: tlsr is fresh, skipping -> {p}")
        except Exception as e:
            if logger:
                logger.warning(f"Taker long/short ratio download failed: {e}")
    elif logger:
        logger.info("Derivatives download disabled")

    on_cfg = cfg["download"].get("onchain", {})
    if bool(on_cfg.get("enabled", False)) and cfg["features"]["feature_groups"].get("onchain", {}).get("enabled", False):
        if logger:
            logger.info("On-chain download/update")
        shift_days = int(on_cfg.get("shift_days", 1))
        timespan = str(on_cfg.get("timespan", "8years"))
        for chart in on_cfg.get("charts", []):
            if chart.strip().lower() in ("market-price", "market_price"):
                if logger:
                    logger.warning("Skipping market-price chart by design.")
                continue
            out = raw_onchain / f"{chart}.csv.gz"
            fresh = _file_ts_is_fresh(out, "ts", "1d", tolerance_steps=max(1, tolerance_steps), unit="datetime")
            if force_download or not fresh:
                download_blockchain_com_chart(client, chart, timespan, shift_days, out, logger=logger)
            elif logger:
                logger.info(f"Resume: onchain series fresh, skipping -> {out}")
    elif logger:
        logger.info("On-chain download disabled")

    if cfg["download"].get("macro_fred", {}).get("enabled", False):
        mf = cfg["download"]["macro_fred"]
        try:
            download_fred_series(
                client,
                base_url=str(mf.get("base_url")),
                series=list(mf.get("series", [])),
                out_dir=raw_macro,
                shift_days=int(mf.get("shift_days", 1)),
                logger=logger,
            )
        except Exception as e:
            if logger:
                logger.warning(f"Macro FRED download failed: {e}")
    elif logger:
        logger.info("Macro FRED download disabled")

    if cfg["download"].get("sentiment_fng", {}).get("enabled", False):
        sf = cfg["download"]["sentiment_fng"]
        try:
            download_fear_greed_index(
                client,
                base_url=str(sf.get("base_url", "https://api.alternative.me/fng/")),
                out_dir=raw_sentiment,
                limit=int(sf.get("limit", 0) or 0),
                shift_days=int(sf.get("shift_days", 1)),
                logger=logger,
            )
        except Exception as e:
            if logger:
                logger.warning(f"Sentiment FNG download failed: {e}")
    elif logger:
        logger.info("Sentiment FNG download disabled")

    if cfg["download"].get("crypto_market_data", {}).get("enabled", False):
        cm = cfg["download"]["crypto_market_data"]
        try:
            download_crypto_market_data(
                client,
                base_url=str(cm.get("base_url")),
                datasets=list(cm.get("datasets", [])),
                out_dir=raw_cmd,
                prefix=str(cm.get("prefix", "cmd_")),
                shift_days=int(cm.get("shift_days", 1)),
                logger=logger,
            )
        except Exception as e:
            if logger:
                logger.warning(f"crypto-market-data download failed: {e}")
    elif logger:
        logger.info("crypto-market-data download disabled")

    if cfg["download"].get("cftc_cot", {}).get("enabled", False):
        cc = cfg["download"]["cftc_cot"]
        try:
            download_cftc_tff_futures_only(
                client,
                base_url=str(cc.get("base_url")),
                out_dir=raw_cftc,
                contract_market_name=str(cc.get("contract_market_name", "BITCOIN")),
                min_year=int(cc.get("min_year", 2017)),
                shift_days=int(cc.get("shift_days", 7)),
                max_records=int(cc.get("max_records", 50000)),
                logger=logger,
            )
        except Exception as e:
            if logger:
                logger.warning(f"CFTC COT download failed: {e}")
    elif logger:
        logger.info("CFTC COT download disabled")


def build_feature_dataset(cfg: Dict[str, Any], logger=None, force_rebuild: bool = False) -> Path:
    return build_features(cfg, logger=logger, force_rebuild=force_rebuild)


def refresh_prediction_artifacts(
    cfg: Dict[str, Any],
    logger=None,
    *,
    run_id: Optional[str] = None,
    force_download: bool = False,
    repair_gaps: bool = False,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    download_data(cfg, logger=logger, force_download=force_download, repair_gaps=repair_gaps)
    dataset_path = build_feature_dataset(cfg, logger=logger, force_rebuild=force_rebuild)
    prediction = predict_next(cfg, run_id=run_id, logger=logger)
    return {"dataset_path": str(dataset_path), "prediction": prediction}
