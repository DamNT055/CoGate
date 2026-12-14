# CoGate

**Consensus-gated supervision for semi-supervised decentralized federated learning.**

<p align="center"><img src="assets/concept.png" width="100%" alt="Self-admission spreads a wrong label over the graph; CoGate's teacher vote stops it"></p>

## About

In decentralized federated learning, clients train on their own data and exchange models only with
their neighbors, without a central server. When labels are scarce and the data are non-IID, a client
without labels must train on pseudo-labels built from its own predictions. A confident wrong label
then reinforces itself in local training and spreads to the neighbors through model mixing.

CoGate stops this with two parts:

- **Consensus-Gated Supervision (CGS).** A client admits a pseudo-label only if it is confident and its
  two views of the sample agree. A label-free client also needs all its teachers, the neighbors that
  hold labels, to name the same class, and weights the label by their agreement. Each admitted label
  is a client-Bayes target, which removes the class bias the models share, estimated by gossip over
  the network, and keeps the client's own class prior.
- **Spectral-Gram Mixing (SGM).** The classifiers are mixed with a blend of two matrices: one computed
  from sketches of the clients' updates, which aligns the updates, and the fastest-mixing matrix of the
  graph, which guarantees contraction.

On MNIST, Fashion-MNIST and CIFAR-10, CoGate improves on SemiDFL, the strongest baseline, most where
labels are scarcest and the data most skewed.

## License

Apache License 2.0.
