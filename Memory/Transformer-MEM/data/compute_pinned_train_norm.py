import importlib.util
import sys

def load_exact_normalizer(source):
    spec = importlib.util.spec_from_file_location("pinned_openpi_normalize", source)
    normalize = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = normalize
    spec.loader.exec_module(normalize)
    return normalize
