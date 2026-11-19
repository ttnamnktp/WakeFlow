import importlib


def configured_reasoners(cfg):
    result = []

    for spec in cfg.get("reasoning_pipeline", {}).get("modules", []):

        if not spec.get("enabled", True):
            continue

        module_path, class_name = spec["class"].split(":", 1)

        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)

        instance = cls(**spec.get("params", {}))

        if not callable(getattr(instance, "process", None)):
            raise TypeError(
                f"{spec['class']} must implement process(context)"
            )

        result.append((spec["name"], instance))

    return result