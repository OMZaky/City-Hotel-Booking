"""Modern tabular MLP architectures and booking-time encoders for Task B (IsCanceled)."""

from __future__ import annotations

import copy
import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from hotel_ml.data.splits import assert_no_forbidden_columns

LEAD_BINS = [-1, 7, 30, 90, 180, 10000]
LEAD_LABELS = ["0-7d", "8-30d", "31-90d", "91-180d", "181d+"]


class RichBookingFeatures(BaseEstimator, TransformerMixin):
    """Stateless booking-time feature builder derived solely from the 18 approved columns."""

    NUMERIC_COLS: ClassVar[list[str]] = [
        "LeadTime",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "HasCompany",
        "MonthSin",
        "MonthCos",
        "WeekSin",
        "WeekCos",
        "ArrivalDayOfWeek",
        "ArrivalIsWeekend",
        "IsPeakSummer",
        "BookingMonthSin",
        "BookingMonthCos",
        "BookingDayOfWeek",
        "BookingIsWeekend",
        "LogLeadTime",
        "SqrtLeadTime",
        "IsZeroLeadTime",
        "IsShortLead",
        "IsLongLead",
        "IsUltraLongLead",
        "TotalNights",
        "LogTotalNights",
        "WeekendShare",
        "HasWeekend",
        "LeadPerNight",
        "TotalGuests",
        "HasKids",
        "IsSolo",
        "IsLargeParty",
        "HasAgent",
    ]

    LOW_CARD_CATS: ClassVar[list[str]] = [
        "ArrivalDateMonth",
        "Meal",
        "MarketSegment",
        "DistributionChannel",
        "ReservedRoomType",
        "CustomerType",
        "Seg_x_Channel",
        "Seg_x_Customer",
        "LeadBin_x_Segment",
    ]

    HIGH_CARD_CATS: ClassVar[list[str]] = [
        "Agent",
        "Seg_x_Room",
        "Agent_x_Segment",
        "Meal_x_Room",
    ]

    def fit(self, X: pd.DataFrame, y: Any = None) -> RichBookingFeatures:
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        out = X.copy()

        cat_base = [
            "ArrivalDateMonth",
            "Meal",
            "MarketSegment",
            "DistributionChannel",
            "ReservedRoomType",
            "Agent",
            "CustomerType",
        ]
        for col in cat_base:
            out[col] = out[col].astype(str).str.strip()

        arrival_dt = pd.to_datetime(out["ArrivalDate"])
        lead = np.clip(out["LeadTime"].fillna(0.0).to_numpy(dtype=float), 0.0, None)
        booking_dt = arrival_dt - pd.to_timedelta(lead, unit="D")

        arr_month = arrival_dt.dt.month.to_numpy(dtype=float)
        arr_week = out["ArrivalDateWeekNumber"].fillna(1.0).to_numpy(dtype=float)
        arr_dow = arrival_dt.dt.dayofweek.to_numpy(dtype=int)
        bk_month = booking_dt.dt.month.to_numpy(dtype=float)
        bk_dow = booking_dt.dt.dayofweek.to_numpy(dtype=int)

        out["MonthSin"] = np.sin(2.0 * np.pi * arr_month / 12.0)
        out["MonthCos"] = np.cos(2.0 * np.pi * arr_month / 12.0)
        out["WeekSin"] = np.sin(2.0 * np.pi * arr_week / 53.0)
        out["WeekCos"] = np.cos(2.0 * np.pi * arr_week / 53.0)
        out["ArrivalDayOfWeek"] = arr_dow
        out["ArrivalIsWeekend"] = (arr_dow >= 4).astype(int)
        out["IsPeakSummer"] = np.isin(arr_month.astype(int), [6, 7, 8]).astype(int)

        out["BookingMonthSin"] = np.sin(2.0 * np.pi * bk_month / 12.0)
        out["BookingMonthCos"] = np.cos(2.0 * np.pi * bk_month / 12.0)
        out["BookingDayOfWeek"] = bk_dow
        out["BookingIsWeekend"] = (bk_dow >= 4).astype(int)

        wknd = out["StaysInWeekendNights"].fillna(0.0).to_numpy(dtype=float)
        wkdy = out["StaysInWeekNights"].fillna(0.0).to_numpy(dtype=float)
        total_nights = np.maximum(wknd + wkdy, 1.0)

        adults = out["Adults"].fillna(1.0).to_numpy(dtype=float)
        children = out["Children"].fillna(0.0).to_numpy(dtype=float)
        babies = out["Babies"].fillna(0.0).to_numpy(dtype=float)
        total_guests = adults + children + babies

        out["LogLeadTime"] = np.log1p(lead)
        out["SqrtLeadTime"] = np.sqrt(lead)
        out["IsZeroLeadTime"] = (lead == 0).astype(int)
        out["IsShortLead"] = (lead <= 7).astype(int)
        out["IsLongLead"] = (lead >= 90).astype(int)
        out["IsUltraLongLead"] = (lead >= 180).astype(int)
        out["TotalNights"] = total_nights
        out["LogTotalNights"] = np.log1p(total_nights)
        out["WeekendShare"] = wknd / total_nights
        out["HasWeekend"] = (wknd > 0).astype(int)
        out["LeadPerNight"] = np.log1p(lead / total_nights)
        out["TotalGuests"] = total_guests
        out["HasKids"] = ((children + babies) > 0).astype(int)
        out["IsSolo"] = (total_guests <= 1.0).astype(int)
        out["IsLargeParty"] = (adults >= 3.0).astype(int)
        out["HasAgent"] = out["Agent"].ne("no agent").astype(int)

        lead_bin = pd.cut(lead, bins=LEAD_BINS, labels=LEAD_LABELS).astype(str)
        out["Seg_x_Channel"] = out["MarketSegment"] + "|" + out["DistributionChannel"]
        out["Seg_x_Room"] = out["MarketSegment"] + "|" + out["ReservedRoomType"]
        out["Seg_x_Customer"] = out["MarketSegment"] + "|" + out["CustomerType"]
        out["Agent_x_Segment"] = out["Agent"] + "|" + out["MarketSegment"]
        out["Meal_x_Room"] = out["Meal"] + "|" + out["ReservedRoomType"]
        out["LeadBin_x_Segment"] = lead_bin + "|" + out["MarketSegment"]

        keep_cols = self.NUMERIC_COLS + self.LOW_CARD_CATS + self.HIGH_CARD_CATS
        return out[keep_cols]


class RealMLPScaler(BaseEstimator, TransformerMixin):
    """Robust median/IQR scaler followed by smooth clipping x / sqrt(1 + (x/limit)^2)."""

    def __init__(self, clip_limit: float = 3.0) -> None:
        self.clip_limit = clip_limit

    def fit(self, X: np.ndarray, y: Any = None) -> RealMLPScaler:
        arr = np.asarray(X, dtype=np.float32)
        self.median_ = np.nanmedian(arr, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        iqr = q75 - q25
        std = np.nanstd(arr, axis=0)
        scale = np.where(iqr > 1e-6, iqr / 1.34898, np.where(std > 1e-6, std, 1.0))
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        z = (arr - self.median_) / self.scale_
        lim = float(self.clip_limit)
        return (z / np.sqrt(1.0 + (z / lim) ** 2)).astype(np.float32)


class PiecewiseLinearEncoder(BaseEstimator, TransformerMixin):
    """Piecewise Linear Encoding (Gorishniy et al., NeurIPS 2022) for numeric features."""

    def __init__(self, n_bins: int = 16) -> None:
        self.n_bins = n_bins

    def fit(self, X: np.ndarray, y: Any = None) -> PiecewiseLinearEncoder:
        arr = np.asarray(X, dtype=np.float32)
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges_: list[np.ndarray] = []
        for j in range(arr.shape[1]):
            col = arr[:, j]
            qs = np.unique(np.nanquantile(col, quantiles))
            if len(qs) < 2:
                val = float(np.nanmedian(col)) if len(col) else 0.0
                qs = np.array([val - 0.5, val + 0.5], dtype=np.float32)
            self.edges_.append(qs.astype(np.float32))
        self.n_features_out_ = sum(len(e) - 1 for e in self.edges_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        chunks: list[np.ndarray] = []
        for j, edges in enumerate(self.edges_):
            col = arr[:, j : j + 1]
            left = edges[:-1]
            width = np.maximum(edges[1:] - left, 1e-6)
            encoded = np.clip((col - left) / width, 0.0, 1.0)
            chunks.append(encoded.astype(np.float32))
        return np.hstack(chunks)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Log-frequency encoder fit on training categories; unseen categories map to 0."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> FrequencyEncoder:
        df = pd.DataFrame(X).astype(str)
        n_rows = float(max(len(df), 1))
        denom = math.log1p(n_rows)
        self.maps_: list[dict[str, float]] = []
        for c in df.columns:
            counts = df[c].value_counts()
            self.maps_.append({str(k): math.log1p(float(v)) / denom for k, v in counts.items()})
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X).astype(str)
        cols = [
            df.iloc[:, idx].map(lambda v, m=m: m.get(v, 0.0)).to_numpy(dtype=np.float32)
            for idx, m in enumerate(self.maps_)
        ]
        return np.column_stack(cols).astype(np.float32)


def build_mlp_preprocessor(
    *,
    use_ple: bool = True,
    n_ple_bins: int = 16,
    use_target_enc: bool = True,
    min_agent_frequency: int = 20,
    min_interaction_frequency: int = 30,
) -> Pipeline:
    """Build leakage-free preprocessing for modern tabular MLPs."""
    num_cols = RichBookingFeatures.NUMERIC_COLS
    low_cats = RichBookingFeatures.LOW_CARD_CATS
    high_cats = RichBookingFeatures.HIGH_CARD_CATS
    all_cats = low_cats + high_cats

    transformers: list[tuple[str, object, list[str]]] = [
        (
            "num_robust",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RealMLPScaler())]),
            num_cols,
        ),
    ]
    if use_ple:
        transformers.append(
            (
                "num_ple",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("ple", PiecewiseLinearEncoder(n_bins=n_ple_bins))]),
                num_cols,
            )
        )

    transformers.extend(
        [
            (
                "cat_low",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)),
                    ]
                ),
                low_cats,
            ),
            (
                "cat_high",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=min_agent_frequency,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                ["Agent"],
            ),
            (
                "cat_inter",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=min_interaction_frequency,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                [c for c in high_cats if c != "Agent"],
            ),
            (
                "cat_freq",
                Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("freq", FrequencyEncoder())]),
                all_cats,
            ),
        ]
    )

    if use_target_enc:
        transformers.append(
            (
                "cat_te",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "te",
                            TargetEncoder(
                                cv=5,
                                smooth="auto",
                                target_type="binary",
                            ),
                        ),
                    ]
                ),
                all_cats,
            )
        )

    ct = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
    return Pipeline(steps=[("features", RichBookingFeatures()), ("transform", ct)])


class _PeriodicEmbedding(nn.Module):
    """Learnable Periodic (sin/cos) + Linear + SiLU embeddings for scaled numeric inputs."""

    def __init__(self, n_num: int, n_bins: int = 8, dim_per_feat: int = 8, sigma: float = 0.25) -> None:
        super().__init__()
        self.n_num = n_num
        self.freqs = nn.Parameter(torch.randn(n_num, n_bins) * sigma)
        self.proj = nn.Parameter(torch.randn(n_num, 2 * n_bins, dim_per_feat) / math.sqrt(2 * n_bins))
        self.bias = nn.Parameter(torch.zeros(n_num, dim_per_feat))
        self.out_dim = n_num * dim_per_feat

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        out = torch.einsum("bni,nio->bno", periodic, self.proj) + self.bias.unsqueeze(0)
        return torch.nn.functional.silu(out).reshape(x_num.shape[0], -1)


class _ResNetBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _ResNetPLRNet(nn.Module):
    def __init__(self, in_dim: int, n_cont: int, width: int, n_blocks: int, dropout: float) -> None:
        super().__init__()
        self.n_cont = min(n_cont, in_dim)
        self.plr = _PeriodicEmbedding(self.n_cont) if self.n_cont > 0 else None
        trunk_in = (in_dim - self.n_cont) + (self.plr.out_dim if self.plr is not None else 0)
        self.input_layer = nn.Linear(trunk_in, width)
        self.blocks = nn.ModuleList([_ResNetBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plr is not None:
            x = torch.cat([self.plr(x[:, : self.n_cont]), x[:, self.n_cont :]], dim=-1)
        h = self.input_layer(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class _RealMLPNet(nn.Module):
    """RealMLP-style diagonal feature scaling + smooth SiLU trunk."""

    def __init__(self, in_dim: int, width: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        self.diag_scale = nn.Parameter(torch.ones(in_dim))
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)])
            d = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x * self.diag_scale))


class _SwiGLUNet(nn.Module):
    """Gated SiLU linear-unit residual network."""

    def __init__(self, in_dim: int, width: int, n_blocks: int, dropout: float) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(n_blocks)])
        self.w_gate = nn.ModuleList([nn.Linear(width, width * 2) for _ in range(n_blocks)])
        self.w_out = nn.ModuleList([nn.Linear(width, width) for _ in range(n_blocks)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for norm, gate, out in zip(self.norms, self.w_gate, self.w_out, strict=True):
            z = gate(norm(h))
            u, v = z.chunk(2, dim=-1)
            h = h + self.drop(out(torch.nn.functional.silu(u) * v))
        return self.head(h)


class _BatchEnsembleLinear(nn.Module):
    """Rank-1 multiplicative BatchEnsemble layer used in TabM (ICLR 2025)."""

    def __init__(self, in_dim: int, out_dim: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.r = nn.Parameter(torch.empty(k, in_dim))
        self.s = nn.Parameter(torch.empty(k, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        with torch.no_grad():
            self.r.bernoulli_(0.5).mul_(2.0).sub_(1.0)
            self.s.bernoulli_(0.5).mul_(2.0).sub_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, k, in_dim)
        h = self.linear(x * self.r.unsqueeze(0))
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class _TabMNet(nn.Module):
    """Parameter-efficient TabM implicit ensemble of k=16 MLPs."""

    def __init__(
        self,
        in_dim: int,
        n_cont: int,
        width: int,
        n_layers: int,
        dropout: float,
        k: int = 16,
    ) -> None:
        super().__init__()
        self.k = k
        self.n_cont = min(n_cont, in_dim)
        self.plr = _PeriodicEmbedding(self.n_cont, n_bins=6, dim_per_feat=6) if self.n_cont > 0 else None
        trunk_in = (in_dim - self.n_cont) + (self.plr.out_dim if self.plr is not None else 0)

        self.be_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        d = trunk_in
        for _ in range(n_layers):
            self.be_layers.append(_BatchEnsembleLinear(d, width, k))
            self.norms.append(nn.LayerNorm(width))
            d = width
        self.drop = nn.Dropout(dropout)
        self.head = _BatchEnsembleLinear(width, 1, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plr is not None:
            x = torch.cat([self.plr(x[:, : self.n_cont]), x[:, self.n_cont :]], dim=-1)
        h = x.unsqueeze(1).expand(-1, self.k, -1)
        for be, norm in zip(self.be_layers, self.norms, strict=True):
            h = self.drop(torch.nn.functional.silu(norm(be(h))))
        return self.head(h).squeeze(-1)  # (batch, k)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _build_torch_net(
    arch: str,
    in_dim: int,
    n_cont: int,
    width: int,
    n_layers: int,
    dropout: float,
    k_ensemble: int,
) -> nn.Module:
    if arch == "resnet_plr":
        return _ResNetPLRNet(in_dim, n_cont, width, n_layers, dropout)
    if arch == "realmlp":
        return _RealMLPNet(in_dim, width, n_layers, dropout)
    if arch == "swiglu":
        return _SwiGLUNet(in_dim, width, n_layers, dropout)
    if arch == "tabm":
        return _TabMNet(in_dim, n_cont, width, n_layers, dropout, k=k_ensemble)
    raise ValueError(f"Unknown arch '{arch}'. Expected resnet_plr, realmlp, swiglu, or tabm.")


class TabularMLPClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible PyTorch tabular MLP classifier (GPU-capable, CPU-portable joblib)."""

    def __init__(
        self,
        arch: str = "tabm",
        width: int = 256,
        n_layers: int = 3,
        dropout: float = 0.25,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 512,
        epochs: int = 18,
        label_smoothing: float = 0.02,
        pos_weight: float = 1.0,
        k_ensemble: int = 16,
        n_cont_features: int = len(RichBookingFeatures.NUMERIC_COLS),
        swa_last_k: int = 4,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        self.arch = arch
        self.width = width
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.label_smoothing = label_smoothing
        self.pos_weight = pos_weight
        self.k_ensemble = k_ensemble
        self.n_cont_features = n_cont_features
        self.swa_last_k = swa_last_k
        self.device = device
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> TabularMLPClassifier:
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = X_arr.shape[1]

        dev = _resolve_device(self.device)
        net = _build_torch_net(
            self.arch,
            self.n_features_in_,
            self.n_cont_features,
            self.width,
            self.n_layers,
            self.dropout,
            self.k_ensemble,
        ).to(dev)

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        pw = torch.tensor([self.pos_weight], dtype=torch.float32, device=dev)

        gen = torch.Generator().manual_seed(int(rng.integers(0, 1_000_000)))
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)),
            batch_size=self.batch_size,
            shuffle=True,
            generator=gen,
        )

        snapshots: list[dict[str, torch.Tensor]] = []
        keep_k = max(1, min(self.swa_last_k, self.epochs))

        for ep in range(self.epochs):
            net.train()
            for xb, yb in loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                smooth_y = yb * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

                opt.zero_grad()
                out = net(xb)
                if out.ndim == 2 and out.shape[1] > 1:
                    target = smooth_y.unsqueeze(1).expand_as(out)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target, pos_weight=pw)
                else:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        out.reshape(-1), smooth_y, pos_weight=pw
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= self.epochs - keep_k:
                snapshots.append({name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()})

        # Average last keep_k epoch checkpoints (SWA) on CPU so joblib export stays device-agnostic
        avg_state = copy.deepcopy(snapshots[0])
        if len(snapshots) > 1:
            for name in avg_state:
                if avg_state[name].is_floating_point():
                    stacked = torch.stack([snap[name] for snap in snapshots], dim=0)
                    avg_state[name] = stacked.mean(dim=0)

        self.state_dict_ = avg_state
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        dev = _resolve_device(self.device)
        net = _build_torch_net(
            self.arch,
            self.n_features_in_,
            self.n_cont_features,
            self.width,
            self.n_layers,
            self.dropout,
            self.k_ensemble,
        )
        net.load_state_dict(self.state_dict_)
        net.to(dev).eval()

        probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 4096):
                xb = torch.from_numpy(X_arr[start : start + 4096]).to(dev)
                out = net(xb)
                if out.ndim == 2 and out.shape[1] > 1:
                    p1 = torch.sigmoid(out).mean(dim=1)
                else:
                    p1 = torch.sigmoid(out.reshape(-1))
                probs_list.append(p1.cpu().numpy())

        p_pos = np.concatenate(probs_list, axis=0)
        return np.column_stack([1.0 - p_pos, p_pos]).astype(float)

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.50).astype(int)


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class HybridTabMXGBClassifier(BaseEstimator, ClassifierMixin):
    """Hybrid TabM + XGBoost classifier supporting logit blending and OOF base-margin boosting."""

    def __init__(
        self,
        mode: str = "logit_blend",
        w_tabm: float = 0.55,
        w_xgb: float = 0.45,
        w_realmlp: float = 0.0,
        tabm_pos_weight: float = 1.0,
        xgb_scale_pos_weight: float = 1.0,
        tabm_params: dict[str, Any] | None = None,
        xgb_params: dict[str, Any] | None = None,
        n_oof_folds: int = 5,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.w_tabm = w_tabm
        self.w_xgb = w_xgb
        self.w_realmlp = w_realmlp
        self.tabm_pos_weight = tabm_pos_weight
        self.xgb_scale_pos_weight = xgb_scale_pos_weight
        self.tabm_params = tabm_params
        self.xgb_params = xgb_params
        self.n_oof_folds = n_oof_folds
        self.device = device
        self.random_state = random_state

    def _make_tabm_pipe(self, *, seed: int | None = None) -> Pipeline:
        cfg: dict[str, Any] = {
            "arch": "tabm",
            "width": 128,
            "n_layers": 3,
            "dropout": 0.31470067420386955,
            "lr": 0.0019474567621559778,
            "weight_decay": 0.0012326403640344475,
            "batch_size": 512,
            "epochs": 14,
            "label_smoothing": 0.02,
            "pos_weight": self.tabm_pos_weight,
            "k_ensemble": 24,
            "n_cont_features": len(RichBookingFeatures.NUMERIC_COLS),
            "swa_last_k": 4,
            "device": self.device,
            "random_state": self.random_state if seed is None else seed,
        }
        if self.tabm_params:
            cfg.update(self.tabm_params)
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_mlp_preprocessor(
                        use_ple=False,
                        use_target_enc=True,
                        min_agent_frequency=20,
                        min_interaction_frequency=30,
                    ),
                ),
                ("model", TabularMLPClassifier(**cfg)),
            ]
        )

    def _make_realmlp_pipe(self) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_mlp_preprocessor(
                        use_ple=True,
                        n_ple_bins=16,
                        use_target_enc=True,
                        min_agent_frequency=20,
                        min_interaction_frequency=30,
                    ),
                ),
                (
                    "model",
                    TabularMLPClassifier(
                        arch="realmlp",
                        width=256,
                        n_layers=3,
                        dropout=0.25,
                        lr=1.2e-3,
                        weight_decay=3e-3,
                        batch_size=512,
                        epochs=18,
                        label_smoothing=0.02,
                        pos_weight=self.tabm_pos_weight,
                        n_cont_features=0,
                        swa_last_k=4,
                        device=self.device,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def _make_xgb_parts(self) -> tuple[Pipeline, Any]:
        from xgboost import XGBClassifier

        from hotel_ml.preprocessing import build_supervised_preprocessor

        prep = build_supervised_preprocessor(
            include_arrival_year=False,
            include_arrival_month=True,
            add_cyclical_calendar=False,
            add_stay_guest_ratios=False,
            scale_numeric=False,
            sparse_output=False,
            min_agent_frequency=20,
            min_low_card_frequency=5,
        )
        if self.mode == "base_margin":
            defaults: dict[str, Any] = {
                "n_estimators": 500,
                "learning_rate": 0.015,
                "max_depth": 4,
                "min_child_weight": 10,
                "subsample": 0.75,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.2,
                "reg_lambda": 10.0,
                "gamma": 0.1,
                "scale_pos_weight": self.xgb_scale_pos_weight,
                "tree_method": "hist",
                "device": "cpu",
                "eval_metric": "logloss",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
        else:
            defaults = {
                "n_estimators": 1200,
                "learning_rate": 0.008,
                "max_depth": 5,
                "min_child_weight": 8,
                "subsample": 0.75,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.1,
                "reg_lambda": 8.0,
                "gamma": 0.1,
                "scale_pos_weight": self.xgb_scale_pos_weight,
                "tree_method": "hist",
                "device": "cpu",
                "eval_metric": "logloss",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
        if self.xgb_params:
            defaults.update(self.xgb_params)
        return prep, XGBClassifier(**defaults)

    def fit(self, X: pd.DataFrame, y: Any) -> HybridTabMXGBClassifier:
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        self.classes_ = np.array([0, 1], dtype=int)

        if self.mode == "logit_blend":
            self.tabm_pipe_ = self._make_tabm_pipe()
            self.tabm_pipe_.fit(X, y_arr)

            xgb_prep, xgb_clf = self._make_xgb_parts()
            self.xgb_pipe_ = Pipeline([("prep", xgb_prep), ("model", xgb_clf)])
            self.xgb_pipe_.fit(X, y_arr)

            if self.w_realmlp > 0.0:
                self.realmlp_pipe_: Pipeline | None = self._make_realmlp_pipe()
                self.realmlp_pipe_.fit(X, y_arr)
            else:
                self.realmlp_pipe_ = None
            return self

        if self.mode == "base_margin":
            skf = StratifiedKFold(n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state)
            oof_probs = np.zeros(len(X), dtype=float)
            for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y_arr)):
                fold_pipe = self._make_tabm_pipe(seed=self.random_state + fold_idx)
                fold_pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
                oof_probs[val_idx] = fold_pipe.predict_proba(X.iloc[val_idx])[:, 1]

            self.tabm_pipe_ = self._make_tabm_pipe()
            self.tabm_pipe_.fit(X, y_arr)

            self.xgb_prep_, self.xgb_model_ = self._make_xgb_parts()
            X_xgb = self.xgb_prep_.fit_transform(X, y_arr)
            self.xgb_model_.fit(X_xgb, y_arr, base_margin=_prob_to_logit(oof_probs))
            return self

        raise ValueError(f"Unknown mode '{self.mode}'. Expected 'logit_blend' or 'base_margin'.")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_tabm = self.tabm_pipe_.predict_proba(X)[:, 1]
        if self.mode == "base_margin":
            X_xgb = self.xgb_prep_.transform(X)
            p_pos = self.xgb_model_.predict_proba(X_xgb, base_margin=_prob_to_logit(p_tabm))[:, 1]
            return np.column_stack([1.0 - p_pos, p_pos]).astype(float)

        p_xgb = self.xgb_pipe_.predict_proba(X)[:, 1]
        total_w = float(self.w_tabm + self.w_xgb + self.w_realmlp)
        if total_w <= 0.0:
            raise ValueError("Sum of blend weights must be > 0.")

        z = (self.w_tabm * _prob_to_logit(p_tabm) + self.w_xgb * _prob_to_logit(p_xgb)) / total_w
        if self.realmlp_pipe_ is not None and self.w_realmlp > 0.0:
            p_real = self.realmlp_pipe_.predict_proba(X)[:, 1]
            z = z + (self.w_realmlp / total_w) * _prob_to_logit(p_real)

        p_pos = _sigmoid(z)
        return np.column_stack([1.0 - p_pos, p_pos]).astype(float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.50).astype(int)
