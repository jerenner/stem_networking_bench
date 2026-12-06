"""Write a variant of a receiver config with some keys changed (dotted paths, YAML values).

    python scripts/rx_variant.py BASE.yaml OUT.yaml synthetic.rate_mode=maximum lookback.enabled=false ...

A value is parsed as YAML, so `false`, `15`, `[1, 2]` and `{a: 1}` work; `key=~` deletes the key.
The run directory keeps the resulting config.yaml, so every run stays reproducible.
"""
import sys

import yaml


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    cfg = yaml.safe_load(open(sys.argv[1]))
    for item in sys.argv[3:]:
        path, _, text = item.partition("=")
        keys = path.split(".")
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        value = yaml.safe_load(text)
        if value is None and text.strip() == "~":
            node.pop(keys[-1], None)
        else:
            node[keys[-1]] = value
    with open(sys.argv[2], "w") as f:
        f.write(f"# {' '.join(sys.argv[1:])}\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)


if __name__ == "__main__":
    main()
