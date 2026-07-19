import yaml


class Config(dict):
    def get(self, path, default=None):
        node = self
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh) or {})
