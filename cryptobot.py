#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cryptobot.config import load_config  # noqa: E402
from cryptobot.logging_utils import attach_file_handler, setup_logging  # noqa: E402
from cryptobot.modeling.trainer import train_all  # noqa: E402
from cryptobot.prediction_service import serve_prediction_api  # noqa: E402
from cryptobot.predictor import predict_next  # noqa: E402
from cryptobot.runtime_pipeline import build_feature_dataset, download_data  # noqa: E402
from cryptobot.utils import make_run_id  # noqa: E402


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def cmd_download(cfg: Dict[str, Any], logger, *, force_download: bool, repair_gaps: bool) -> None:
    download_data(cfg, logger=logger, force_download=force_download, repair_gaps=repair_gaps)


def cmd_features(cfg: Dict[str, Any], logger, *, force_rebuild: bool) -> Path:
    out = build_feature_dataset(cfg, logger=logger, force_rebuild=force_rebuild)
    logger.info(f"Features ready: {out}")
    return out


def cmd_train(cfg: Dict[str, Any], logger, *, run_id: Optional[str]) -> Dict[str, Any]:
    out = train_all(cfg, mode="minimal", logger=logger, run_id=run_id)
    logger.info(f"Training complete: run_id={out['run_id']}")
    return out


def cmd_predict(cfg: Dict[str, Any], logger, *, run_id: Optional[str]) -> Dict[str, Any]:
    out = predict_next(cfg, run_id=run_id, logger=logger)
    print(_json_dumps(out))
    return out


def cmd_run_all(
    cfg: Dict[str, Any],
    logger,
    *,
    run_id: Optional[str],
    force_download: bool,
    repair_gaps: bool,
    force_rebuild: bool,
) -> Dict[str, Any]:
    cmd_download(cfg, logger, force_download=force_download, repair_gaps=repair_gaps)
    cmd_features(cfg, logger, force_rebuild=force_rebuild)
    train_result = cmd_train(cfg, logger, run_id=run_id)
    cmd_predict(cfg, logger, run_id=train_result["run_id"])
    return train_result


def _resolve_cfg(config_path: str) -> Dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg.get("project", {}).get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal standalone cryptobot: download, build features, train, predict, serve JSON"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--log-level", default="INFO", help="Log level")
    parser.add_argument("--quiet", action="store_true", help="Reduce console verbosity")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_download = sub.add_parser("download", help="Download raw market data")
    p_download.add_argument("--force-download", action="store_true", help="Ignore freshness checks")
    p_download.add_argument("--repair-gaps", action="store_true", help="Attempt targeted spot gap repair")

    p_features = sub.add_parser("features", help="Build feature dataset")
    p_features.add_argument("--force-rebuild", action="store_true", help="Rebuild even if output exists")

    p_train = sub.add_parser("train", help="Train the model")
    p_train.add_argument("--run-id", default=None, help="Optional run id override")

    p_predict = sub.add_parser("predict", help="Generate prediction JSON from the latest trained run")
    p_predict.add_argument("--run-id", default=None, help="Optional run id override")

    p_run_all = sub.add_parser("run-all", help="download -> features -> train -> predict")
    p_run_all.add_argument("--run-id", default=None, help="Optional run id override")
    p_run_all.add_argument("--force-download", action="store_true", help="Ignore freshness checks")
    p_run_all.add_argument("--repair-gaps", action="store_true", help="Attempt targeted spot gap repair")
    p_run_all.add_argument("--force-rebuild", action="store_true", help="Rebuild feature dataset")

    p_serve = sub.add_parser("serve", help="Serve external prediction JSON over HTTP")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--repair-gaps", action="store_true", help="Attempt targeted spot gap repair")

    args = parser.parse_args()

    cfg = _resolve_cfg(args.config)
    logger = setup_logging(level=args.log_level, quiet=bool(args.quiet))

    if args.cmd == "download":
        cmd_download(cfg, logger, force_download=bool(args.force_download), repair_gaps=bool(args.repair_gaps))
        return

    if args.cmd == "features":
        cmd_features(cfg, logger, force_rebuild=bool(args.force_rebuild))
        return

    if args.cmd == "predict":
        cmd_predict(cfg, logger, run_id=args.run_id)
        return

    if args.cmd == "serve":
        serve_prediction_api(
            config_path=args.config,
            mode=None,
            host=args.host,
            port=args.port,
            logger=logger,
            repair_gaps=bool(args.repair_gaps),
        )
        return

    run_id = args.run_id or make_run_id(Path(cfg["paths"]["artifacts_dir"]))
    run_log = Path(cfg["paths"]["artifacts_dir"]) / "runs" / run_id / "logs" / "run.log"
    attach_file_handler(logger, run_log, level=args.log_level)

    if args.cmd == "train":
        cmd_train(cfg, logger, run_id=run_id)
        return

    if args.cmd == "run-all":
        cmd_run_all(
            cfg,
            logger,
            run_id=run_id,
            force_download=bool(args.force_download),
            repair_gaps=bool(args.repair_gaps),
            force_rebuild=bool(args.force_rebuild),
        )
        return

    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
