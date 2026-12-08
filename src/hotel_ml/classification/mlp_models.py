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
        for col in ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "Agent", "CustomerType"]:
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
        return out[self.NUMERIC_COLS + self.LOW_CARD_CATS + self.HIGH_CARD_CATS]


class RealMLPScaler(BaseEstimator, TransformerMixin):
    def __init__(self, clip_limit: float = 3.0) -> None:
        self.clip_limit = clip_limit

    def fit(self, X: np.ndarray, y: Any = None) -> RealMLPScaler:
        arr = np.asarray(X, dtype=np.float32)
        self.median_ = np.nanmedian(arr, axis=0)
        iqr = np.nanpercentile(arr, 75, axis=0) - np.nanpercentile(arr, 25, axis=0)
        std = np.nanstd(arr, axis=0)
        self.scale_ = np.where(iqr > 1e-6, iqr / 1.34898, np.where(std > 1e-6, std, 1.0)).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=np.float32) - self.median_) / self.scale_
        return (z / np.sqrt(1.0 + (z / float(self.clip_limit)) ** 2)).astype(np.float32)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> FrequencyEncoder:
        df = pd.DataFrame(X).astype(str)
        denom = math.log1p(float(max(len(df), 1)))
        self.maps_ = [{str(k): math.log1p(float(v)) / denom for k, v in df[c].value_counts().items()} for c in df.columns]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X).astype(str)
        cols = [df.iloc[:, idx].map(lambda v, m=m: m.get(v, 0.0)).to_numpy(dtype=np.float32) for idx, m in enumerate(self.maps_)]
        return np.column_stack(cols).astype(np.float32)


def build_mlp_preprocessor(
    *,
    use_target_enc: bool = True,
    min_agent_frequency: int = 20,
    min_interaction_frequency: int = 30,
) -> Pipeline:
    num_cols = RichBookingFeatures.NUMERIC_COLS
    low_cats = RichBookingFeatures.LOW_CARD_CATS
    high_cats = RichBookingFeatures.HIGH_CARD_CATS
    all_cats = low_cats + high_cats

    transformers: list[tuple[str, object, list[str]]] = [
        ("num_robust", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RealMLPScaler())]), num_cols),
        ("cat_low", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False))]), low_cats),
        ("cat_high", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_agent_frequency, sparse_output=False))]), ["Agent"]),
        ("cat_inter", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_interaction_frequency, sparse_output=False))]), [c for c in high_cats if c != "Agent"]),
        ("cat_freq", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("freq", FrequencyEncoder())]), all_cats),
    ]
    if use_target_enc:
        transformers.append(
            ("cat_te", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")), ("te", TargetEncoder(cv=5, smooth="auto", target_type="binary"))]), all_cats)
        )
    ct = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
    return Pipeline(steps=[("features", RichBookingFeatures()), ("transform", ct)])


class _PeriodicEmbedding(nn.Module):
    def __init__(self, n_num: int, n_bins: int = 6, dim_per_feat: int = 6, sigma: float = 0.25) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_num, n_bins) * sigma)
        self.proj = nn.Parameter(torch.randn(n_num, 2 * n_bins, dim_per_feat) / math.sqrt(2 * n_bins))
        self.bias = nn.Parameter(torch.zeros(n_num, dim_per_feat))
        self.out_dim = n_num * dim_per_feat

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        out = torch.einsum("bni,nio->bno", periodic, self.proj) + self.bias.unsqueeze(0)
        return torch.nn.functional.silu(out).reshape(x_num.shape[0], -1)


class _BatchEnsembleLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.r = nn.Parameter(torch.empty(k, in_dim))
        self.s = nn.Parameter(torch.empty(k, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        with torch.no_grad():
            self.r.bernoulli_(0.5).mul_(2.0).sub_(1.0)
            self.s.bernoulli_(0.5).mul_(2.0).sub_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, k, in_dim)
        return self.linear(x * self.r.unsqueeze(0)) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class _TabMNet(nn.Module):
    def __init__(self, in_dim: int, n_cont: int, width: int, n_layers: int, dropout: float, k: int = 24) -> None:
        super().__init__()
        self.k = k
        self.n_cont = min(n_cont, in_dim)
        self.plr = _PeriodicEmbedding(self.n_cont) if self.n_cont > 0 else None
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
        return self.head(h).squeeze(-1)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TabularMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        arch: str = "tabm",
        width: int = 128,
        n_layers: int = 3,
        dropout: float = 0.315,
        lr: float = 0.00195,
        weight_decay: float = 0.00123,
        batch_size: int = 512,
        epochs: int = 14,
        label_smoothing: float = 0.02,
        pos_weight: float = 1.0,
        k_ensemble: int = 24,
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

    def _build_net(self) -> nn.Module:
        if self.arch != "tabm":
            raise ValueError(f"Unsupported arch '{self.arch}', expected 'tabm'.")
        return _TabMNet(self.n_features_in_, self.n_cont_features, self.width, self.n_layers, self.dropout, k=self.k_ensemble)

    def fit(self, X: Any, y: Any) -> TabularMLPClassifier:
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = X_arr.shape[1]

        dev = _resolve_device(self.device)
        net = self._build_net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        pw = torch.tensor([self.pos_weight], dtype=torch.float32, device=dev)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(int(rng.integers(0, 1_000_000))),
        )

        snapshots: list[dict[str, torch.Tensor]] = []
        keep_k = max(1, min(self.swa_last_k, self.epochs))
        for ep in range(self.epochs):
            net.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                smooth_y = yb * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
                opt.zero_grad()
                out = net(xb)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, smooth_y.unsqueeze(1).expand_as(out), pos_weight=pw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= self.epochs - keep_k:
                snapshots.append({name: t.detach().cpu().clone() for name, t in net.state_dict().items()})

        # average last keep_k epochs on CPU so joblib export loads anywhere
        avg_state = copy.deepcopy(snapshots[0])
        if len(snapshots) > 1:
            for name in avg_state:
                if avg_state[name].is_floating_point():
                    avg_state[name] = torch.stack([s[name] for s in snapshots], dim=0).mean(dim=0)
        self.state_dict_ = avg_state
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        dev = _resolve_device(self.device)
        net = self._build_net()
        net.load_state_dict(self.state_dict_)
        net.to(dev).eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 4096):
                xb = torch.from_numpy(X_arr[start : start + 4096]).to(dev)
                probs.append(torch.sigmoid(net(xb)).mean(dim=1).cpu().numpy())
        p_pos = np.concatenate(probs, axis=0)
        return np.column_stack([1.0 - p_pos, p_pos]).astype(float)

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.50).astype(int)


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class HybridTabMXGBClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        mode: str = "logit_blend",
        w_tabm: float = 0.35,
        w_xgb: float = 0.65,
        tabm_pos_weight: float = 1.0,
        xgb_scale_pos_weight: float = 1.0,
        n_oof_folds: int = 5,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.w_tabm = w_tabm
        self.w_xgb = w_xgb
        self.tabm_pos_weight = tabm_pos_weight
        self.xgb_scale_pos_weight = xgb_scale_pos_weight
        self.n_oof_folds = n_oof_folds
        self.device = device
        self.random_state = random_state

    def _make_tabm_pipe(self, *, seed: int | None = None) -> Pipeline:
        return Pipeline(
            [
                ("prep", build_mlp_preprocessor()),
                ("model", TabularMLPClassifier(pos_weight=self.tabm_pos_weight, device=self.device, random_state=self.random_state if seed is None else seed)),
            ]
        )

    def _make_xgb_parts(self) -> tuple[Pipeline, Any]:
        from xgboost import XGBClassifier

        from hotel_ml.preprocessing import make_tree_prep

        prep = make_tree_prep(include_month=True, min_agent_freq=20)
        xgb = XGBClassifier(
            n_estimators=500 if self.mode == "base_margin" else 1200,
            learning_rate=0.015 if self.mode == "base_margin" else 0.008,
            max_depth=4 if self.mode == "base_margin" else 5,
            min_child_weight=10 if self.mode == "base_margin" else 8,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=10.0 if self.mode == "base_margin" else 8.0,
            gamma=0.1,
            scale_pos_weight=self.xgb_scale_pos_weight,
            tree_method="hist",
            device="cpu",
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=-1,
        )
        return prep, xgb

    def fit(self, X: pd.DataFrame, y: Any) -> HybridTabMXGBClassifier:
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        self.classes_ = np.array([0, 1], dtype=int)

        if self.mode == "logit_blend":
            self.tabm_pipe_ = self._make_tabm_pipe()
            self.tabm_pipe_.fit(X, y_arr)
            xgb_prep, xgb_clf = self._make_xgb_parts()
            self.xgb_pipe_ = Pipeline([("prep", xgb_prep), ("model", xgb_clf)])
            self.xgb_pipe_.fit(X, y_arr)
            return self

        if self.mode == "base_margin":
            skf = StratifiedKFold(n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state)
            oof_probs = np.zeros(len(X), dtype=float)
            for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y_arr)):
                fp = self._make_tabm_pipe(seed=self.random_state + fold_idx)
                fp.fit(X.iloc[tr_idx], y_arr[tr_idx])
                oof_probs[val_idx] = fp.predict_proba(X.iloc[val_idx])[:, 1]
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
            p_pos = self.xgb_model_.predict_proba(self.xgb_prep_.transform(X), base_margin=_prob_to_logit(p_tabm))[:, 1]
            return np.column_stack([1.0 - p_pos, p_pos]).astype(float)
        p_xgb = self.xgb_pipe_.predict_proba(X)[:, 1]
        total_w = float(self.w_tabm + self.w_xgb)
        z = (self.w_tabm * _prob_to_logit(p_tabm) + self.w_xgb * _prob_to_logit(p_xgb)) / total_w
        p_pos = _sigmoid(z)
        return np.column_stack([1.0 - p_pos, p_pos]).astype(float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.50).astype(int)
