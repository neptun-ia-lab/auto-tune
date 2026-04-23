import yaml


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(path: str, data: dict) -> None:
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def filter_config(config: dict, to_keep: list[str]) -> dict:
    # to_keep contains a list of nested keys in dot notations
    # we want to retain them and dicard the rest.
    filtered = {}

    for key in to_keep:
        parts = key.split(".")
        current_src = config
        current_dst = filtered

        for part in parts:
            if part in current_src:
                if part not in current_dst:
                    # Copy the value at this level if we don't have remaining
                    # parts to process, otherwise create an empty dict to merge into.
                    if part == parts[-1]:
                        current_dst[part] = current_src[part]
                    else:
                        current_dst[part] = {}
                current_src = current_src[part]
                current_dst = current_dst[part]
            else:
                # The key was not found, move on.
                break

    return filtered
