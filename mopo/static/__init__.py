"""Termination functions required by the retained Hopper pipelines."""

from .hopper import StaticFns as HopperStaticFns


_STATIC_FNS = {"hopper": HopperStaticFns}


def get_static_fns(domain):
    try:
        return _STATIC_FNS[domain.lower()]
    except KeyError:
        raise ValueError("Retained pipelines only support Hopper: {}".format(domain))
