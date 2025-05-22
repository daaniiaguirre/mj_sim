# def add_namespace(specs: mj.MjSpec) -> mj.MjSpec:
#     for att in dir(specs):
#         if not att.startswith("__"):  # Skip magic methods
#             val = getattr(specs, att)
#             print("\t", att, val)
#     return specs
from dataclasses import asdict
from inspect import getmembers, isclass
from typing import Optional

import mujoco as mj


def add_ns(specs: mj.MjSpec, ns: Optional[str] = None) -> mj.MjSpec:
    """Add namespace prefix to all named elements in MuJoCo specification.

    Args:
        specs: MuJoCo model specification
        ns: Namespace prefix to add (default: "dummy/")

    Returns:
        Modified MuJoCo specification with namespaced elements
    """

    if ns is None:
        ns = specs.modelname

    # Ensure namespace ends with slash
    ns = ns if ns.endswith("/") else ns + "/"

    # List of all component types that have name attributes
    component_types = [
        "actuator",
        "body",
        "geom",
        "camera",
        "joint",
        "site",
        "light",
        "mesh",
        "hfield",
        "texture",
        "material",
        "sensor",
        # Note: 'equality' and 'tendon' are handled differently in MuJoCo
    ]

    print([a.name for a in specs.actuators])

    for comp_type in component_types:
        # Get the component group (note singular vs plural)
        try:
            components = getattr(specs, comp_type + "s")  # e.g. 'actuators'
        except AttributeError:
            continue

        # Iterate through all components in this group
        try:
            for component in components:
                if hasattr(component, "name") and component.name:
                    component.name = ns + component.name
        except TypeError:  # Some groups might not be iterable
            continue
    print([a.name for a in specs.actuators])

    return specs
