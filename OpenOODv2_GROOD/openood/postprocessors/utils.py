from openood.utils import Config
from .grood_var_postprocessor import GrOODVarPostprocessor


def get_postprocessor(config: Config):
    postprocessors = {
        "groodvar": GrOODVarPostprocessor,
    }

    return postprocessors[config.postprocessor.name](config)
