import torch
import torch.nn as nn

class VisEntEncoder(nn.Module):
    def __init__(self, vis_emb, num_filters, filter_sizes, vis_seq):
        super(VisEntEncoder, self).__init__()

        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=vis_emb,
                      out_channels=num_filters,
                      kernel_size=fs,
                      padding=fs // 2)
            for fs in filter_sizes
        ])


        self.fc = nn.Linear(num_filters * len(filter_sizes), vis_emb)


        self.relu = nn.ReLU()

    def forward(self, x):

        vis_num, vis_seq, vis_emb = x.size()


        x = x.permute(0, 2, 1)


        conv_outs = [self.relu(conv(x)) for conv in self.convs]


        conv_out = torch.cat(conv_outs, dim=1)


        conv_out = conv_out.permute(0, 2, 1)


        out = self.fc(conv_out)

        return out