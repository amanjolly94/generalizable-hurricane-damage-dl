"""
Vendored verbatim from the comparator's official code release:
  https://github.com/MatZar01/EQ_vis (commit 463984133cece9267b4b1190cebab5e287353614)
  src/fuse.py (fuse_fts) and src/models.py (Stage_Module, Fuse_HV, lines 131-257).
Zarski & Miszczak, "Multi-step feature fusion for natural disaster damage
assessment on satellite images", IEEE Access 12 (2024). Only the import
lines below were added; the class and function bodies are unchanged.

Fuse-function indices are 0-based here and 1-based in the paper's Table I
(paper function k = index k-1 here), so the paper's Fuse_HV (H11, V8)
is fuse_methods={"H": 10, "V": 7}.

Original license:

MIT License

Copyright (c) 2024 Mateusz Żarski

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import copy

import torch
from torch import nn

import torch


def fuse_fts(ft1: torch.Tensor, ft2: torch.Tensor, method: int) -> torch.Tensor:
    if method == 0:
        return ft1 * ft2
    elif method == 1:
        return torch.abs(ft1 - ft2)
    elif method == 2:
        return torch.sqrt(ft1 ** 2 + ft2 ** 2)
    elif method == 3:
        return torch.matmul(ft1, ft2)
    elif method == 4:
        return ft1 + ft2
    elif method == 5:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.mean(fts, dim=1)
    elif method == 6:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.max(fts, dim=1).values
    elif method == 7:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.min(fts, dim=1).values
    elif method == 8:
        return torch.abs(ft1 * ft2)
    elif method == 9:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.prod(fts, dim=1)
    elif method == 10:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.std(fts, dim=1)
    elif method == 11:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.norm(fts, dim=1)
    elif method == 12:
        ft1 = torch.unsqueeze(ft1, dim=1)
        ft2 = torch.unsqueeze(ft2, dim=1)
        fts = torch.concatenate([ft1, ft2], dim=1)
        return torch.var(fts, dim=1)
    else:
        raise NotImplementedError


class Stage_Module(nn.Module):
    def __init__(self, mod_type: str = 'conv', input_filters: int = 3,  conv_filters: int = 32, pool_size: int = 2):
        super().__init__()
        match mod_type:
            case 'conv':
                self.module = nn.Sequential(
                    nn.BatchNorm2d(conv_filters),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.GELU()
                )
            case 'conv_pool':
                self.module = nn.Sequential(
                    nn.BatchNorm2d(conv_filters),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.GELU(),
                    nn.MaxPool2d((pool_size, pool_size))
                )
            case 'conv_upsample':
                self.module = nn.Sequential(
                    nn.BatchNorm2d(input_filters),
                    nn.Conv2d(input_filters, conv_filters//2, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters//2, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.GELU()
                )
            case 'conv_upsample_pool':
                self.module = nn.Sequential(
                    nn.BatchNorm2d(input_filters),
                    nn.Conv2d(input_filters, conv_filters // 2, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters // 2, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.GELU(),
                    nn.MaxPool2d((pool_size, pool_size))
                )
            case 'conv_downsize':
                self.module = nn.Sequential(
                    nn.BatchNorm2d(conv_filters),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), 1, 1),
                    nn.Conv2d(conv_filters, conv_filters, (3, 3), stride=(pool_size, pool_size), padding=(1, 1)),
                    nn.GELU()
                )

    def forward(self, x):
        return self.module(x)


class Fuse_HV(nn.Module):  # Former Fuse_Mk4
    def __init__(self, input_size: list, output_size: int, fuse_methods: dict):
        super().__init__()
        self.fuse_v = fuse_methods['V']
        self.fuse_h = fuse_methods['H']
        filter_count = 96
        # Stage 1
        self.stage_1_A = Stage_Module(mod_type='conv_upsample', input_filters=input_size[-1], conv_filters=filter_count)
        self.stage_1_B = copy.deepcopy(self.stage_1_A)
        self.stage_1_downsize = Stage_Module(mod_type='conv_downsize', conv_filters=filter_count, pool_size=4)

        # Stage 2
        self.stage_2_A = Stage_Module(mod_type='conv_pool', conv_filters=filter_count, pool_size=2)
        self.stage_2_B = copy.deepcopy(self.stage_2_A)
        self.stage_2_downsize = Stage_Module(mod_type='conv_downsize', conv_filters=filter_count, pool_size=2)

        # Stage 3
        self.stage_3_A = Stage_Module(mod_type='conv_pool', conv_filters=filter_count, pool_size=2)
        self.stage_3_B = copy.deepcopy(self.stage_3_A)

        # Stage 4
        self.stage_4_A = Stage_Module(conv_filters=filter_count)
        self.stage_4_B = copy.deepcopy(self.stage_4_A)

        # Stage 5
        self.stage_5 = Stage_Module(mod_type='conv_pool', conv_filters=filter_count, pool_size=2)

        # Stage 6
        self.stage_6 = Stage_Module(mod_type='conv_pool', conv_filters=filter_count, pool_size=4)

        # final classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7*7*filter_count, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, output_size)
        )

    def forward(self, ft1: torch.Tensor, ft2: torch.Tensor) -> torch.Tensor:
        # Stage 1
        emb_A = self.stage_1_A(ft1)
        emb_B = self.stage_1_B(ft2)
        fused_1 = fuse_fts(emb_A, emb_B, method=self.fuse_h)
        fused_1 = self.stage_1_downsize(fused_1)

        # Stage 2
        emb_A = self.stage_2_A(emb_A)
        emb_B = self.stage_2_B(emb_B)
        fused_2 = fuse_fts(emb_A, emb_B, method=self.fuse_h)
        fused_2 = self.stage_2_downsize(fused_2)
        fused_2 = fuse_fts(fused_1, fused_2, method=self.fuse_v)

        # Stage 3
        emb_A = self.stage_3_A(emb_A)
        emb_B = self.stage_3_B(emb_B)
        fused_3 = fuse_fts(emb_A, emb_B, method=self.fuse_h)
        fused_3 = fuse_fts(fused_2, fused_3, method=self.fuse_v)

        # Stage 4
        emb_A = self.stage_4_A(emb_A)
        emb_B = self.stage_4_B(emb_B)
        fused_4 = fuse_fts(emb_A, emb_B, method=self.fuse_h)
        fused_4 = fuse_fts(fused_3, fused_4, method=self.fuse_v)

        # Stage 5
        emb = self.stage_5(fused_4)

        # Stage 6
        emb = self.stage_6(emb)

        logits = self.classifier(emb)
        return logits
