"""Strict structural recognition of a supported decoder."""

import torch
import torch.nn.functional as F

from torch.fx import Node

from .reference import flat_full_decoder


class UnsupportedDecoderGraph(RuntimeError):
    pass


INPUT_NAMES = (
    "x", "cos", "sin",
    "kc", "vc", "pos",
)

WEIGHT_NAMES = (
    "wn1", "wq", "wk", "wv", "wo",
    "wn2", "wg", "wu", "wd",
)

ALL_NAMES = INPUT_NAMES + WEIGHT_NAMES


def require(condition, message):

    if not condition:

        raise UnsupportedDecoderGraph(message)


def graph_output(gm):

    outputs = [
        node
        for node in gm.graph.nodes
        if node.op == "output"
    ]

    require(
        len(outputs) == 1,
        "Expected one FX output"
    )

    value = outputs[0].args[0]

    wrapped = isinstance(value, tuple)

    if wrapped:

        require(
            len(value) == 1,
            "Expected a single decoder result"
        )

        value = value[0]

    require(
        isinstance(value, Node),
        "Unsupported graph output"
    )

    return value, wrapped


def normalized_kwargs(node):

    kwargs = dict(node.kwargs)

    if (
        node.op == "call_function"
        and node.target is F.silu
    ):

        kwargs.setdefault(
            "inplace", False
        )

    return kwargs


def match_decoder(gm):

    template = torch.fx.symbolic_trace(
        flat_full_decoder
    )

    template.graph.lint()
    gm.graph.lint()

    expected_root, _ = graph_output(template)

    actual_root, wrapped = graph_output(gm)

    forward = {}
    reverse = {}
    roles = {}

    def compare(expected, actual):

        if isinstance(expected, Node):

            require(
                isinstance(actual, Node),
                "Expected FX node"
            )

            if expected in forward:

                require(
                    forward[expected] is actual,
                    "Graph dependency mismatch"
                )

                return

            require(
                actual not in reverse,
                "Unexpected graph-node alias"
            )

            require(
                expected.op == actual.op,
                "FX operation mismatch"
            )

            forward[expected] = actual
            reverse[actual] = expected

            if expected.op == "placeholder":

                roles[str(expected.target)] = actual

                return

            require(
                expected.target == actual.target,
                f"Operator mismatch: "
                f"{expected.target} vs {actual.target}"
            )

            compare(
                expected.args,
                actual.args
            )

            compare(
                normalized_kwargs(expected),
                normalized_kwargs(actual)
            )

        elif isinstance(expected, (tuple, list)):

            require(
                type(expected) is type(actual)
                and len(expected) == len(actual),
                "Argument sequence mismatch"
            )

            for a, b in zip(expected, actual):

                compare(a, b)

        elif isinstance(expected, dict):

            require(
                isinstance(actual, dict)
                and expected.keys() == actual.keys(),
                "Keyword arguments mismatch"
            )

            for key in expected:

                compare(
                    expected[key],
                    actual[key]
                )

        else:

            require(
                type(expected) is type(actual)
                and expected == actual,
                f"Constant mismatch: "
                f"{expected!r} vs {actual!r}"
            )

    compare(expected_root, actual_root)

    expected_nodes = {
        n for n in template.graph.nodes
        if n.op != "output"
    }

    actual_nodes = {
        n for n in gm.graph.nodes
        if n.op != "output"
    }

    require(
        set(forward) == expected_nodes,
        "Incomplete template match"
    )

    require(
        set(reverse) == actual_nodes,
        "Unexpected additional graph operations"
    )

    require(
        set(roles) == set(ALL_NAMES),
        "Incorrect decoder input roles"
    )

    # Preserve operation ordering, including cache
    # writes and subsequent cache reads.

    expected_calls = [
        forward[n]
        for n in template.graph.nodes
        if n.op in (
            "call_function", "call_method"
        )
    ]

    actual_calls = [
        n for n in gm.graph.nodes
        if n.op in (
            "call_function", "call_method"
        )
    ]

    require(
        expected_calls == actual_calls,
        "Stateful operation ordering mismatch"
    )

    writes = [
        n for n in actual_calls
        if n.op == "call_method"
        and n.target == "index_copy_"
    ]

    require(
        len(writes) == 2,
        "Expected exactly two cache writes"
    )

    require(
        writes[0].args[0] is roles["kc"]
        and writes[1].args[0] is roles["vc"],
        "Unexpected cache mutation targets"
    )

    require(
        writes[0].args[1] == 0
        and writes[1].args[1] == 0,
        "Incorrect cache mutation dimension"
    )

    require(
        writes[0].args[2] is writes[1].args[2],
        "K/V cache position mismatch"
    )

    placeholders = [
        n for n in gm.graph.nodes
        if n.op == "placeholder"
    ]

    node_to_role = {
        node: role
        for role, node in roles.items()
    }

    order = tuple(
        node_to_role[node]
        for node in placeholders
    )

    return order, wrapped
