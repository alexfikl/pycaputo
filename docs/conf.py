# SPDX-FileCopyrightText: 2023-2024 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: CC0-1.0

# https://www.sphinx-doc.org/en/master/usage/configuration.html
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html

from __future__ import annotations

import os
import sys
from importlib import metadata
from typing import TYPE_CHECKING, Any

from docutils import nodes

if TYPE_CHECKING:
    from collections.abc import Callable

    from docutils.parsers.rst.states import Inliner
    from sphinx.addnodes import pending_xref
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment

# {{{ project information

m = metadata.metadata("pycaputo")
project = m["Name"]
author = m["Author-email"]
copyright = f"2023 {author}"  # ruff:ignore[builtin-variable-shadowing]
version = m["Version"]
release = version
url = "https://github.com/alexfikl/pycaputo"

# }}}

# {{{ sphinx extras


def autolink(
    pattern: str,
) -> Callable[..., tuple[list[nodes.Node], list[str]]]:
    def role(
        name: str,
        rawtext: str,
        text: str,
        lineno: int,
        inliner: Inliner,
        options: dict[str, Any] | None = None,
        context: list[Any] | None = None,
    ) -> tuple[list[nodes.Node], list[str]]:
        if options is None:
            options = {}

        if context is None:
            context = []

        url = pattern.format(number=text)
        node = nodes.reference(rawtext, f"#{text}", refuri=url, **options)
        return [node], []

    return role


def add_dataclass_annotation(
    app: Sphinx,
    name: str,
    obj: type,
    options: dict[str, Any],
    bases: list[type],
) -> None:
    from dataclasses import is_dataclass

    if is_dataclass(obj):
        # NOTE: this needs to be a string because `dataclass` is a function, not
        # a class, so Sphinx gets confused when it tries to insert it into the docs
        bases.append(":func:`dataclasses.dataclass`")

    if object in bases:
        # NOTE: not very helpful to show inheritance from "object"
        bases.remove(object)


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    if domain != "py" or not info["module"]:
        return None

    modname = info["module"]
    objname = info["fullname"]

    mod = sys.modules.get(modname)
    if not mod:
        return None

    obj = mod
    for part in objname.split("."):
        try:
            obj = getattr(obj, part)
        except Exception:
            return None

    import inspect

    try:
        moduleparts = obj.__module__.split(".")
        filepath = f"{os.path.join(*moduleparts)}.py"
    except Exception:
        return None

    # FIXME: this checks if the module is actually the `__init__.py`. Is there
    # any easier way to figure that out?
    if mod.__name__ == obj.__module__ and mod.__spec__.submodule_search_locations:
        filepath = os.path.join(*moduleparts, "__init__.py")

    try:
        source, lineno = inspect.getsourcelines(obj)
    except Exception:
        return None
    else:
        linestart, linestop = lineno, lineno + len(source) - 1

    return f"{url}/blob/main/src/{filepath}#L{linestart}-L{linestop}"


def process_autodoc_missing_reference(
    app: Sphinx,
    env: BuildEnvironment,
    node: pending_xref,
    contnode: nodes.Text | nodes.TextElement,
) -> nodes.TextElement | None:
    """Fix missing references due to string annotations."""

    target = node["reftarget"]
    if target not in custom_type_links:
        return None

    from docutils.nodes import Text

    inventory, reftarget, reftype = custom_type_links[target]
    if "." in reftarget:
        module, objname = reftarget.rsplit(".", maxsplit=1)
    else:
        module = objname = reftarget

    if isinstance(contnode, Text):
        if app.config.autodoc_typehints_format == "short":
            contnode = Text(objname)
        else:
            contnode = Text(reftarget)

    if inventory:
        node.attributes["py:module"] = module
        node.attributes["reftype"] = reftype
        node.attributes["reftarget"] = reftarget

        from sphinx.ext import intersphinx

        return intersphinx.resolve_reference_in_inventory(
            env, inventory, node, contnode
        )
    else:
        target = target.split(".")[-1]
        py_domain = env.get_domain("py")
        return py_domain.resolve_xref(
            env, node["refdoc"], app.builder, reftype, target, node, contnode
        )


def setup(app: Sphinx) -> None:
    (tmp_url,) = (
        v for k, v in m.items() if k.startswith("Project-URL") and "Repository" in v
    )
    project_url = tmp_url.split(" ")[-1]

    app.add_role("ghpr", autolink(f"{project_url}/pull/{{number}}"))
    app.add_role("ghissue", autolink(f"{project_url}/issues/{{number}}"))
    app.connect("autodoc-process-bases", add_dataclass_annotation)
    app.connect("missing-reference", process_autodoc_missing_reference)


# }}}

# {{{ general configuration

# needed extensions
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "sphinx_design",
]

# extension for source files
source_suffix = {".rst": "restructuredtext"}
# name of the main (master) document
master_doc = "index"
# min sphinx version
needs_sphinx = "6.0"
# files to ignore
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
# highlighting
pygments_style = "sphinx"

html_theme = "sphinx_book_theme"
html_title = project
html_theme_options = {
    "show_toc_level": 3,
    "use_source_button": True,
    "use_repository_button": True,
    "navigation_with_keys": True,
    "repository_url": "https://github.com/alexfikl/pycaputo",
    "repository_branch": "main",
    "icon_links": [
        {
            "name": "Release",
            "url": "https://github.com/alexfikl/pycaputo/releases",
            "icon": "https://img.shields.io/github/v/release/alexfikl/pycaputo",
            "type": "url",
        },
        {
            "name": "License",
            "url": "https://github.com/alexfikl/pycaputo/tree/main/LICENSES",
            "icon": "https://img.shields.io/badge/License-MIT-blue.svg",
            "type": "url",
        },
        {
            "name": "CI",
            "url": "https://github.com/alexfikl/pycaputo/actions/workflows/ci.yml",
            "icon": "https://github.com/alexfikl/pycaputo/actions/workflows/ci.yml/badge.svg",
            "type": "url",
        },
        {
            "name": "Issues",
            "url": "https://github.com/alexfikl/pycaputo/issues",
            "icon": "https://img.shields.io/github/issues/alexfikl/pycaputo",
            "type": "url",
        },
    ],
}

html_static_path = ["_static"]
html_css_files = [
    "css/custom.css",
]

# }}}

# {{{ internationalization

language = "en"

# }}

# {{{ extension settings

autoclass_content = "class"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": None,
    "show-inheritance": None,
}

# }}}

# {{{ links

intersphinx_mapping = {
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "python": ("https://docs.python.org/3", None),
    "rich": ("https://rich.readthedocs.io/en/stable", None),
    "pymittagleffler": ("https://mittagleffler.readthedocs.io/en/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

# }}}

# {{{

nitpick_ignore_regex = [
    # NOTE: https://github.com/sphinx-doc/sphinx/issues/14159
    ("py:class", r".*list\[tuple\[float"),
    ("py:class", r".*dict\[str"),
    # NOTE: this is not a documented scipy class.
    ("py:class", r".*rv_frozen"),
    # NOTE: PEP 695 type parameters are not resolved by Sphinx.
    ("py:class", r"^(D|F|P|R|T|C|IntegratorCacheT)$"),
    ("py:obj", r"^typing\.F$"),
]

# fmt: off
custom_type_links = {
    # numpy
    "DTypeLike": ("numpy", "numpy.typing.DTypeLike", "obj"),
    "np.complexfloating": ("numpy", "numpy.complexfloating", "class"),
    "np.floating": ("numpy", "numpy.floating", "class"),
    "np.integer": ("numpy", "numpy.integer", "class"),
    "np.random.Generator": ("numpy", "numpy.random.Generator", "class"),
    # pycaputo
}
# fmt: on

# }}}
