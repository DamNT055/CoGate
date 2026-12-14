"""Pooled class marginal of the pseudo-labelling clients, tracked by gossip.

Each M/U client keeps its own predicted class marginal pi_i (the EMA of its raw two-view
targets over its n_i unlabeled samples). Dividing a target by pi_i removes the client's own
label skew together with the class bias of the model. The pooled marginal
sum_j n_j pi_j / sum_j n_j averages the clients' skews out, because the partition keeps the
global class balance, so dividing by it removes only the bias the models share.

Ratio dynamic-average consensus over the M/U subgraph: every round each client mixes its pair
(a_i, b_i) with its M/U neighbours under Metropolis weights and adds the change in its own
(n_i pi_i, n_i):
    a^{t+1} = W a^t + x^{t+1} - x^t,    b^{t+1} = W b^t + n^{t+1} - n^t,
so sum_i a_i = sum_i x_i holds at every round and a_i / b_i converges to sum_j x_j / sum_j n_j.
One C-vector and one scalar per edge and round.

Relays (--marginal_relay): on a graph whose M/U subgraph is disconnected, the L-clients join
the gossip with zero mass (x_L = 0, n_L = 0). The sums, and hence the pooled value, are
unchanged; only the graph over members and relays must be connected. Without relays the
object is exactly the M/U-only consensus above.
"""
import torch


def metropolis_weights(adjacency):
    """Doubly stochastic Metropolis-Hastings weights of an undirected graph."""
    a = torch.as_tensor(adjacency) != 0
    a = (a | a.T) & ~torch.eye(len(a), dtype=torch.bool)
    deg = a.sum(dim=1).tolist()
    w = torch.zeros(a.shape, dtype=torch.float64)
    for i in range(len(a)):
        for j in torch.nonzero(a[i]).flatten().tolist():
            w[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        w[i, i] = 1.0 - float(w[i].sum())
    return w


class MarginalConsensus:
    def __init__(self, adjacency, members, relays=()):
        self.members = sorted(int(m) for m in members)
        self.relays = sorted(set(int(r) for r in relays) - set(self.members))
        # Gossip nodes: members first, so without relays every index is as before.
        self.nodes = self.members + self.relays
        adjacency = torch.as_tensor(adjacency) != 0
        self.W = metropolis_weights(adjacency[self.nodes][:, self.nodes])
        # A disconnected subgraph cannot reach the pooled value; W is symmetric.
        second = torch.linalg.eigvalsh(self.W).abs().sort(descending=True).values[1]
        if float(second) >= 1.0 - 1e-9:
            what = 'the M/U subgraph' if not self.relays else 'the graph over M/U clients and relays'
            raise ValueError(f'{what} is disconnected, so consensus cannot pool it')
        self.a = self.b = self.x = self.n = None

    def step(self, marginals, counts):
        """One gossip round. marginals/counts map each member to its pi_i and n_i.

        Returns {member: estimate of the pooled marginal}, or None until every member has a
        marginal (the first scan has not happened yet).
        """
        if any(marginals.get(m) is None or not counts.get(m) for m in self.members):
            return None
        x = torch.stack([float(counts[m]) * torch.as_tensor(marginals[m]).detach().double().cpu()
                         for m in self.members])
        n = torch.tensor([float(counts[m]) for m in self.members], dtype=torch.float64)
        if self.relays:
            # Zero mass: a relay forwards its neighbours' pairs and adds nothing to the sums.
            x = torch.cat([x, x.new_zeros(len(self.relays), x.shape[1])])
            n = torch.cat([n, n.new_zeros(len(self.relays))])
        if self.a is None:
            self.a, self.b = x.clone(), n.clone()
        else:
            self.a = self.W @ self.a + (x - self.x)
            self.b = self.W @ self.b + (n - self.n)
        self.x, self.n = x, n
        # Members only: a relay holds no marginal and may still have b = 0.
        k = len(self.members)
        estimates = self.a[:k] / self.b[:k].unsqueeze(1)
        return {m: estimates[i].float() for i, m in enumerate(self.members)}

    def pooled(self):
        """The value every estimate converges to (diagnostics only)."""
        return (self.x.sum(dim=0) / self.n.sum()).float()
