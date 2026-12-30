"""Pictures of the influence networks through training: all components in one line, every link as an arc above it, and the hubs in colour.

Only the drawing is new. Edges, centralities and hubs (down to the elbow) are those of the other tabs, and every edge is drawn. `river` sums the
strength of the same edges by the component that sends and by the one that receives, so both sides have the same total at every checkpoint."""
import numpy as np
import pandas as pd

from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository

from .hubs import members, site

ORDER = ["attn.q", "attn.rot_q", "attn.k", "attn.rot_k", "attn.v", "attn.z", "mlp.post"]  # of the components inside a layer
WIDE = len(ORDER) + 2  # a layer and the gap after it
LINK = "#59627a"
EARLY = 4  # last layer of the early values and head outputs in the river
SENDERS = {"Embedding": "#8c0f3d", "MLP 0": "#d81b60", "MLPs 1 to 3": "#ee7ba2", f"Values, head outputs 0 to {EARLY}": "#a593e3", "All others": "#dfe1e8"}
RECEIVERS = {"MLPs": "#0b7f8f", "Head outputs": "#3aa9b8", "Values": "#83cad3", "Queries, keys": "#c8e6ea"}
ROLES = {"Sending": "out_strength", "In between": "betweenness", "Receiving": "in_strength"}  # a hub of several takes the first
COLORS = {"Sending": "#d81b60", "In between": "#5b3fc4", "Receiving": "#0b95a8", "No hub": "#c3c8d3"}
TYPES = {"embed": "Embedding", "attn.q": "Query", "attn.k": "Key", "attn.rot_q": "Rotary query", "attn.rot_k": "Rotary key", "attn.v": "Value",
         "attn.z": "Head output", "mlp.post": "MLP"}


def title(component):
    layer, kind = site(component)
    return TYPES.get(kind, kind) + ("" if layer < 0 else f" {layer}")


def load(exports, task, model, replacement, threshold):
    """Networks of one setting: names, steps, W (steps x sources x targets, strength of the edges), hub (role -> steps x components)."""
    repository = Repository([str(exports)])
    found = [x for row, _, x in rq._each_setting(repository, replacement, lambda e, t: (e, t)) if row.task == task and row.model.split("/")[-1] == model]
    if not found:
        raise ValueError(f"No networks for {task}, {model}, {replacement}")
    export, trajectory = found[0]
    c = repository.select(export, "components", trajectory, ["step", "component", "metric", "value"], threshold=threshold)
    c = c[c.metric.isin(list(ROLES.values()))]
    steps, names = sorted(int(s) for s in c.step.unique()), sorted(c.component.unique(), key=site)
    hub = {}
    for role, metric in ROLES.items():
        is_hub, columns = members(c[c.metric == metric], steps)
        hub[role] = pd.DataFrame(is_hub, columns=columns)[names].to_numpy(bool)
    e = repository.select(export, "edges", trajectory, ["step", "source", "target", "strength"], threshold=threshold)
    e = e[e.step.isin(steps)]
    W, at = np.zeros((len(steps), len(names), len(names))), {n: i for i, n in enumerate(names)}
    W[np.searchsorted(steps, e.step), e.source.map(at), e.target.map(at)] = e.strength
    return dict(names=names, steps=steps, W=W, hub=hub)


def role(hub, t):
    """Role of every component at checkpoint number t."""
    out = np.full(hub["Sending"].shape[1], "No hub", object)
    for r in reversed(ROLES):
        out[hub[r][t]] = r
    return out


def line(names):
    """Place of every component on the line: the embedding, then layer by layer."""
    return np.array([-3. if layer < 0 else layer * WIDE + ORDER.index(kind) for layer, kind in map(site, names)])


def arcs(x, a, b, points=40):
    """links x points x 2: half circles from x[a] to x[b]."""
    turn = np.linspace(np.pi, 0, points)[None]
    middle, half = ((x[a] + x[b]) / 2)[:, None], ((x[b] - x[a]) / 2)[:, None]
    return np.stack([middle + half * np.cos(turn), np.abs(half) * np.sin(turn)], -1)


def sender(name):
    layer, kind = site(name)
    if layer < 0:
        return "Embedding"
    if kind == "mlp.post" and layer < 4:
        return "MLP 0" if layer == 0 else "MLPs 1 to 3"
    return list(SENDERS)[3] if kind in ("attn.v", "attn.z") and layer <= EARLY else "All others"


def receiver(name):
    return {"mlp.post": "MLPs", "attn.z": "Head outputs", "attn.v": "Values"}.get(site(name)[1], "Queries, keys")


def river(net):
    """(sent, received): checkpoints x groups, the total strength of the links by the group that sends and by the group that receives them."""
    out = []
    for groups, of, axis in ((SENDERS, sender, 2), (RECEIVERS, receiver, 1)):
        each, group = net["W"].sum(axis), np.array([of(n) for n in net["names"]])
        out.append(pd.DataFrame({g: each[:, group == g].sum(1) for g in groups}, index=net["steps"]))
    return out
