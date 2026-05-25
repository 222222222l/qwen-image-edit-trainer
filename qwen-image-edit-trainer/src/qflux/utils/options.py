import argparse
from typing import Any

import yaml

from qflux.data.config import ResumeConfig, TrMode, load_config_from_yaml


def parse_override(raw_override: str) -> tuple[str, Any]:
    if "=" not in raw_override:
        raise ValueError(f"Invalid override '{raw_override}'. Expected KEY=VALUE format.")

    key, raw_value = raw_override.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Invalid override '{raw_override}'. Override key must be non-empty.")

    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse override '{raw_override}': {exc}") from exc
    return key, value


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--config",
        type=str,
        default="",
        required=True,
        help="path to config",
    )
    parser.add_argument("--resume", type=str, default="", help="path to resume checkpoint")
    parser.add_argument("--cache", action="store_true", help="cache the dataset")
    parser.add_argument("--fit-no-cache", action="store_true", help="force non-cache mode for training")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override nested config values, e.g. --set model.lora.r=32",
    )
    args = parser.parse_args()

    if args.config == "":
        raise ValueError("config file is required")

    overrides = [parse_override(raw_override) for raw_override in args.overrides]
    config = load_config_from_yaml(args.config, overrides=overrides)

    if args.resume:
        resume_arg = args.resume.strip()
        if resume_arg.lower() == "latest":
            config.resume = ResumeConfig(enabled=True, mode="latest", path=None)
        else:
            config.resume = ResumeConfig(enabled=True, mode="manual", path=resume_arg)

    if args.cache:
        config.mode = TrMode.cache
    elif args.fit_no_cache:
        config.mode = TrMode.fit
        config.cache.use_cache = False
        config.data.init_args.use_cache = False
    else:
        config.mode = TrMode.fit
    return config
