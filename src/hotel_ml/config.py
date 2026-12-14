from pathlib import Path

import yaml

DEFAULT_CONFIG_VERSION = "v1"


def get_project_root():
    return Path(__file__).resolve().parents[2]


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_base_config():
    return load_yaml(get_project_root() / "configs" / "base.yaml")


def load_task_config(task, version=DEFAULT_CONFIG_VERSION):
    return load_yaml(get_project_root() / "configs" / task / version / "config.yaml")


def resolve_path(path):
    p = Path(path)
    if p.is_absolute():
        return p
    return get_project_root() / p


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_artifacts_dir(task=None):
    base = get_project_root() / "artifacts"
    if task:
        return ensure_dir(base / task)
    return ensure_dir(base)


def get_outputs_dir(task):
    return ensure_dir(get_project_root() / "outputs" / task)


def get_tables_dir():
    return ensure_dir(get_project_root() / "reports" / "tables")


def get_figures_dir():
    return ensure_dir(get_project_root() / "reports" / "figures")
