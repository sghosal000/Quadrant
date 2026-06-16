from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class CatalogConfig:
    path: Path
    mag_limit: float
    columns: dict[str, str]

@dataclass(frozen=True)
class Config:
    catalog: CatalogConfig
    seed: int

DEFAULT_CONFIG_PATH = Path("quadrant.toml")

def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    
    catalog_data = data.get("catalog")
    if not catalog_data:
        raise ValueError("Missing 'catalog' table in config")

    # [catalog.columns] is a sub-table, so tomllib nests it under 'catalog'.
    columns = catalog_data.get("columns")
    if not columns:
        raise ValueError("Missing 'catalog.columns' table in config")

    run_data = data.get("run")
    if not run_data:
        raise ValueError("Missing 'run' table in config")

    catalog = CatalogConfig(
        path=Path(catalog_data["path"]),
        mag_limit=catalog_data["mag_limit"],
        columns=columns,
    )
    return Config(catalog=catalog, seed=run_data["seed"])