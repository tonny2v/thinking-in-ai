"""Bag-of-embeddings versus a GRU, and a tiny next-token training loop."""
import torch
from torch import nn


class BagClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(6, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, ids):
        return self.head(self.embedding(ids).mean(1))


class GRULanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(6, 16)
        self.rnn = nn.GRU(16, 24, batch_first=True)
        self.head = nn.Linear(24, 6)

    def forward(self, ids):
        state, _ = self.rnn(self.embedding(ids))
        return self.head(state)


def main():
    torch.manual_seed(7)
    bag, gru = BagClassifier().eval(), GRULanguageModel().eval()
    ids = torch.tensor([[1, 2, 3, 1, 2, 4]])
    torch.testing.assert_close(bag(ids), bag(ids.flip(1)))
    assert (gru(ids)[:, -1] - gru(ids.flip(1))[:, -1]).abs().max() > 1e-5
    altered = ids.clone(); altered[:, 3:] = 5
    torch.testing.assert_close(gru(ids)[:, :3], gru(altered)[:, :3])
    documents = torch.randint(1, 6, (400, 8))
    labels = ((documents == 1).sum(1) > (documents == 2).sum(1)).long()
    classifier_opt = torch.optim.Adam(bag.parameters(), lr=.03)
    for _ in range(60):
        classification_loss = nn.functional.cross_entropy(bag(documents[:300]), labels[:300])
        classifier_opt.zero_grad(); classification_loss.backward(); classifier_opt.step()
    with torch.no_grad():
        accuracy = (bag(documents[300:]).argmax(-1) == labels[300:]).float().mean().item()
    assert accuracy > .9
    # Fixed synthetic grammar: abcabd repeats. Evaluation uses later positions
    # of the same process, NOT held-out natural-language documents.
    stream = torch.tensor([1, 2, 3, 1, 2, 4] * 150)
    windows = stream.unfold(0, 13, 1)
    train, target = windows[:500, :-1], windows[:500, 1:]
    test, truth = windows[700:, :-1], windows[700:, 1:]
    opt = torch.optim.Adam(gru.parameters(), lr=.02)
    def loss(x, y):
        return nn.functional.cross_entropy(gru(x).flatten(0, 1), y.flatten())
    initial = loss(test, truth).item()
    for _ in range(80):
        value = loss(train, target)
        opt.zero_grad(); value.backward(); opt.step()
    with torch.no_grad():
        final = loss(test, truth).item()
    assert final < initial / 2
    print(f'classic_language PASS: bag accuracy={accuracy:.4f}; order invariance; GRU causality; synthetic NLL {initial:.4f} -> {final:.4f}')


if __name__ == '__main__':
    main()
