"""在 ReChorus 中实现 BSARec（Shin 等，AAAI 2024）。"""
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel


class BSABlock(nn.Module):
    def __init__(self, width, heads, dropout, cutoff, alpha, length_weight=False):
        super().__init__()
        # rfft 只输出单边谱。按原实现，c=4 时保留第 0、1、2 个频点。
        self.bins = cutoff // 2 + 1
        self.alpha = alpha
        self.length_weight = length_weight
        self.sqrt_beta = nn.Parameter(torch.randn(width))
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.frequency_norm = nn.LayerNorm(width)
        self.attention_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, valid, causal_mask):
        context, _ = self.attention(x, x, x, attn_mask=causal_mask,
                                    key_padding_mask=~valid, need_weights=False)
        attentive = self.attention_norm(x + self.drop(context))
        if self.alpha:
            spectrum = torch.fft.rfft(x, dim=1, norm="ortho")
            mask = torch.arange(spectrum.size(1), device=x.device) < self.bins
            low = torch.fft.irfft(spectrum * mask[None, :, None], n=x.size(1), dim=1, norm="ortho")
            high = x - low
            filtered = low + self.sqrt_beta.square() * high
            spectral = self.frequency_norm(x + self.drop(filtered))
            alpha = self.alpha
            if self.length_weight:
                # 每条历史单独计算权重，长度达到窗口上限时与固定权重相同。
                alpha = alpha * valid.sum(dim=1)[:, None, None] / x.size(1)
            hidden = alpha * spectral + (1 - alpha) * attentive
        else:
            hidden = attentive
        return self.output_norm(hidden + self.drop(self.ffn(hidden))) * valid.unsqueeze(-1)


class BSARec(SequentialModel):
    reader, runner = "SeqReader", "BaseRunner"
    extra_log_args = ["emb_size", "num_heads", "num_layers", "cutoff", "alpha", "objective", "length_weight"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=16)
        parser.add_argument("--num_heads", type=int, default=2)
        parser.add_argument("--num_layers", type=int, default=1)
        parser.add_argument("--cutoff", type=int, default=4)
        parser.add_argument("--alpha", type=float, default=0.5)
        parser.add_argument("--length_weight", action="store_true")
        parser.add_argument("--objective", choices=["bpr", "ce"], default="bpr")
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if not 0 <= args.alpha <= 1 or not 0 <= args.cutoff <= self.history_max:
            raise ValueError("Invalid alpha or cutoff for this history window")
        if self.history_max < 1 or args.num_layers < 1 or args.emb_size % args.num_heads:
            raise ValueError("A positive window and block count, and divisible head width are required")
        width = args.emb_size
        self.objective = args.objective
        self.items = nn.Embedding(self.item_num, width, padding_idx=0)
        self.positions = nn.Embedding(self.history_max + 1, width, padding_idx=0)
        self.input_norm = nn.LayerNorm(width)
        self.dropout_layer = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList(BSABlock(width, args.num_heads, args.dropout, args.cutoff, args.alpha,
                                           args.length_weight)
                                    for _ in range(args.num_layers))
        self.register_buffer("steps", torch.arange(self.history_max), persistent=False)
        future = torch.ones(self.history_max, self.history_max, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)
        self.apply(self.init_weights)

    def forward(self, feed_dict):
        history = feed_dict["history_items"]
        lengths = feed_dict["lengths"]
        # 框架默认补到批内最长序列。做 FFT 前再补到固定长度，保持频点一致。
        history = F.pad(history, (0, self.history_max - history.shape[1]))
        valid = history != 0
        positions = (lengths[:, None] - self.steps) * valid
        x = self.dropout_layer(self.input_norm(self.items(history) + self.positions(positions)))
        x = x * valid.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, valid, self.future)
        last = x[torch.arange(len(x), device=x.device), lengths - 1]
        candidates = self.items(feed_dict["item_id"])
        result = {"prediction": (last[:, None] * candidates).sum(-1)}
        if self.training and self.objective == "ce":
            result["all_logits"] = last @ self.items.weight[1:].T
            # 原生 BaseRunner 会打乱候选顺序。单独取正例 ID，去掉第 0 行后下标减一。
            result["target"] = feed_dict["target_item"] - 1
        return result

    def loss(self, out_dict):
        if self.objective == "ce":
            return F.cross_entropy(out_dict["all_logits"], out_dict["target"])
        return super().loss(out_dict)

    class Dataset(SequentialModel.Dataset):
        def _get_feed_dict(self, index):
            row = super()._get_feed_dict(index)
            row["target_item"] = self.data["item_id"][index]
            return row

