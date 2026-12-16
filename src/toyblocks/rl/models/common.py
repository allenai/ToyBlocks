import torch.nn as nn


def weight_init(m):
    """Custom weight init for Conv2D and Linear layers."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.02, 0.02)
    elif isinstance(m, nn.ParameterList):
        for _, p in enumerate(m):
            if p.dim() == 3:  # Linear
                p: nn.Linear
                nn.init.orthogonal_(p.weight.data)  # Weight
                p.bias.data.fill_(0.0)
    elif isinstance(m, nn.LSTMCell):
        # orthogonal per-gate blocks (gate order i, f, g, o), forget gate bias 1.0
        # from https://proceedings.mlr.press/v37/jozefowicz15.pdf
        hs = m.hidden_size
        for w in (m.weight_ih, m.weight_hh):
            for i in range(0, 4 * hs, hs):
                nn.init.orthogonal_(w.data[i : i + hs])
        if m.bias_ih is not None:
            m.bias_ih.data.fill_(0.0)
            m.bias_ih.data[hs : 2 * hs].fill_(1.0)
        if m.bias_hh is not None:
            m.bias_hh.data.fill_(0.0)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        # delta-orthogonal init from https://arxiv.org/pdf/1806.05393.pdf
        assert m.weight.size(2) == m.weight.size(3)
        m.weight.data.fill_(0.0)
        if m.bias is not None:
            m.bias.data.fill_(0.0)
        mid = m.weight.size(2) // 2
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)
