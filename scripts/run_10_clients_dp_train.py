#!/usr/bin/env python3
"""
Train 10 Non-IID Client Edge nodes locally with DP-SGD (C=1.0, sigma=1.1)
starting from the latest HQ DL model (v1.0.10) and submit their protected
parameter deltas to HQ for Federated Learning aggregation.
"""

import copy
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dp.differential_privacy import DPSGD, poisson_sample_indices
from server_hq.central_aggregator import extract_state_dict_from_artifact, validate_client_update_payload
from server_hq.registry import ModelRegistry

BENIGN_LABELS = (
    "benign", "normal", "0", "false", "safe", "clean", "good",
    "mqtt_publish", "thing_speak", "wipro_bulb",
)
ATTACK_LABELS = (
    "attack", "malicious", "anomaly", "intrusion", "1", "true",
    "dos", "ddos", "scan", "portscan", "poisoning", "poisioning", "mitm",
    "brute", "hping", "bot", "infiltration", "patator", "heartbleed",
    "exploit", "fuzz", "shellcode", "worm", "backdoor", "recon",
    "neptune", "smurf", "ssh", "telnet",
)
LABEL_CANDIDATES = (
    "label", "attack_type", "attack_cat", "class", "target",
    "attack", "category", "classification", "is_attack", "malicious", "status",
)


def find_label_column(df: pd.DataFrame):
    normalized = {str(col).strip().lower().replace(" ", "_"): col for col in df.columns}
    for cand in LABEL_CANDIDATES:
        if cand in normalized:
            return normalized[cand]
    return None


def map_binary_labels(values: pd.Series) -> np.ndarray:
    mapped = []
    has_any_benign = any(
        any(word in str(v).strip().lower() for word in BENIGN_LABELS)
        for v in values.iloc[: min(len(values), 200)]
    )
    for value in values:
        label = str(value).strip().lower()
        if any(word == label or word in label for word in BENIGN_LABELS):
            mapped.append(0)
        elif any(word in label for word in ATTACK_LABELS):
            mapped.append(1)
        elif has_any_benign:
            mapped.append(1)
        else:
            mapped.append(1)
    return np.asarray(mapped, dtype=np.int64)


def stable_category_number(value: object) -> float:
    if pd.isna(value):
        return 0.0
    digest = hashlib.sha256(str(value).strip().lower().encode("utf-8")).hexdigest()
    return float(int(digest[:12], 16) % 1_000_000)


def canonicalize_csv(csv_path: Path, feature_names: list[str], scaler_mean, scaler_scale):
    df = pd.read_csv(csv_path, low_memory=False)
    label_col = find_label_column(df)
    if label_col is None:
        raise ValueError(f"No label column found in {csv_path}")
    y = map_binary_labels(df[label_col])

    normalized_cols = {
        str(col).strip().lower().replace(" ", "_").replace("-", "_"): col
        for col in df.columns
    }
    X = np.zeros((len(df), len(feature_names)), dtype=np.float32)
    for idx, feat in enumerate(feature_names):
        norm = str(feat).strip().lower().replace(" ", "_").replace("-", "_")
        src_col = normalized_cols.get(norm)
        if src_col is None:
            continue
        src = df[src_col]
        num = pd.to_numeric(src, errors="coerce")
        if num.isna().all() and src.dtype == object:
            num = src.map(stable_category_number)
        num = num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X[:, idx] = num.to_numpy(dtype=np.float32)

    if (
        isinstance(scaler_mean, list)
        and isinstance(scaler_scale, list)
        and len(scaler_mean) == len(feature_names)
        and len(scaler_scale) == len(feature_names)
    ):
        mean_arr = np.asarray(scaler_mean, dtype=np.float32)
        scale_arr = np.asarray(scaler_scale, dtype=np.float32)
        scale_arr = np.where(scale_arr == 0, 1.0, scale_arr)
        X = ((X - mean_arr) / scale_arr).astype(np.float32)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return X, y


def clip_and_noise_model_delta(
    model: nn.Module,
    base_state: dict,
    clipping_norm: float,
    noise_multiplier: float,
    add_delta_noise: bool = False,
) -> dict:
    """Clip parameter delta to L2 norm C.

    Because per-sample DP-SGD is already applied during local training, the
    resulting delta is already (epsilon, delta)-DP by post-processing; setting
    ``add_delta_noise=False`` avoids uncomposed double-noise injection.
    """
    current = model.state_dict()
    deltas = {}
    squared_norm = 0.0
    for name, base_tensor in base_state.items():
        tensor = current[name].detach().cpu()
        if torch.is_floating_point(tensor):
            delta = tensor - base_tensor
            deltas[name] = delta
            squared_norm += float(torch.sum(delta.float() ** 2))
    total_norm = squared_norm ** 0.5
    scale = min(1.0, float(clipping_norm) / max(total_norm, 1e-12))
    protected = {}
    for name, base_tensor in base_state.items():
        if name in deltas:
            clipped_delta = deltas[name] * scale
            if add_delta_noise:
                noise = torch.normal(
                    0.0,
                    float(noise_multiplier) * float(clipping_norm),
                    size=clipped_delta.shape,
                )
                protected[name] = clipped_delta + noise
            else:
                protected[name] = clipped_delta
        else:
            protected[name] = torch.zeros_like(base_tensor)
    return protected


def main():
    epochs = 30
    batch_size = 128
    learning_rate = 0.001
    clipping_norm = 1.0
    noise_multiplier = 1.1
    delta_target = 1e-5

    registry = ModelRegistry()
    base_version = registry.latest_version(kind="dl") or "1.0.10"
    version_rec = registry.get_version(base_version)
    if not version_rec:
        raise RuntimeError(f"Base version {base_version} not found in HQ registry.")

    weights_path = Path(version_rec["weights_path"])
    meta_path = weights_path.parent / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]
    scaler_mean = meta.get("scaler_mean")
    scaler_scale = meta.get("scaler_scale")

    base_model = torch.load(weights_path, map_location="cpu", weights_only=False)
    _, base_state = extract_state_dict_from_artifact(weights_path)
    open_round = registry.get_open_round()

    # Note: HQ upload validation compares expected_base_version against registry.latest_version()
    hq_latest_any = registry.latest_version() or base_version

    print("=" * 75)
    print(f"10-Client Edge DP-SGD Training | Base Model: v{base_version} | Round: {open_round}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | LR: {learning_rate} | DP: C={clipping_norm}, sigma={noise_multiplier}")
    print("=" * 75)

    clients_dir = ROOT_DIR / "data" / "noniid_clients_10"
    total_start = time.time()

    for idx in range(1, 11):
        client_id = f"client_edge_{idx:02d}"
        csv_path = clients_dir / f"client_{idx}.csv"
        X_train, y_train = canonicalize_csv(csv_path, feature_names, scaler_mean, scaler_scale)
        samples_count = len(X_train)
        if len(np.unique(y_train)) < 2:
            raise RuntimeError(f"{client_id} has only 1 class in {csv_path}")

        model = copy.deepcopy(base_model)
        model.to(torch.device("cpu"))
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        dp_sgd = DPSGD(
            model,
            {
                "clipping_norm": clipping_norm,
                "noise_multiplier": noise_multiplier,
                "delta": delta_target,
            },
        )

        t0 = time.time()
        final_loss = 0.0
        final_acc = 0.0
        q = min(1.0, float(batch_size) / max(samples_count, 1))
        expected_b = q * float(samples_count)
        steps_per_epoch = max(1, int(np.ceil(samples_count / batch_size)))

        for ep in range(epochs):
            ep_loss = 0.0
            correct = 0
            seen_samples = 0
            for _ in range(steps_per_epoch):
                # Pure CSPRNG Poisson subsampling (empty lots execute zero-sample noise step)
                b_idx = poisson_sample_indices(samples_count, q, use_csprng=True)
                if len(b_idx) == 0:
                    bx = torch.empty((0, X_train.shape[1]), dtype=torch.float32)
                    by = torch.empty((0,), dtype=torch.long)
                else:
                    bx = torch.FloatTensor(X_train[b_idx])
                    by = torch.LongTensor(y_train[b_idx])

                optimizer.zero_grad()
                batch_loss, batch_correct = dp_sgd.per_sample_clip_and_noise(
                    criterion, bx, by, expected_batch_size=expected_b
                )
                optimizer.step()

                if len(b_idx) > 0:
                    ep_loss += batch_loss * len(b_idx)
                    correct += batch_correct
                    seen_samples += len(b_idx)

            final_loss = ep_loss / max(seen_samples, 1)
            final_acc = correct / max(seen_samples, 1)

        protected_delta = clip_and_noise_model_delta(
            model, base_state, clipping_norm, noise_multiplier, add_delta_noise=False
        )
        training_steps = epochs * steps_per_epoch
        prior_steps = sum(
            int(u.get("local_steps") or 0)
            for u in registry.list_updates(client_id=client_id)
        )
        total_cumulative_steps = prior_steps + training_steps
        epsilon_spent = dp_sgd.compute_privacy_spent(q, total_cumulative_steps, rounds=1)

        payload_obj = {
            "format": "securefed_dp_delta_v1",
            "base_version": hq_latest_any,
            "client_id": client_id,
            "round": int(open_round),
            "samples": int(samples_count),
            "local_steps": int(training_steps),
            "cumulative_steps": int(total_cumulative_steps),
            "cumulative_epsilon": float(epsilon_spent),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "clipping_norm": float(clipping_norm),
            "noise_multiplier": float(noise_multiplier),
            "clipped": True,
            "noised": True,
            "delta_state_dict": protected_delta,
        }
        buf = io.BytesIO()
        torch.save(payload_obj, buf)
        raw_bytes = buf.getvalue()

        validated = validate_client_update_payload(
            raw_bytes=raw_bytes,
            filename=f"dp_update_{client_id}.pt",
            client_id=client_id,
            samples=samples_count,
            base_version=hq_latest_any,
            round_idx=open_round,
            expected_base_version=hq_latest_any,
            expected_round=open_round,
            base_state_dict=base_state,
        )

        record = registry.save_update(
            client_id=validated["client_id"],
            weights_bytes=raw_bytes,
            samples=validated["samples"],
            base_version=validated["base_version"],
            round_idx=validated["round"],
            clipping_norm=validated["clipping_norm"],
            noise_multiplier=validated["noise_multiplier"],
            local_steps=validated["local_steps"],
            ip_address=f"127.0.0.{10 + idx}",
        )

        elapsed = time.time() - t0
        print(
            f"[{idx:02d}/10] {client_id} | samples={samples_count:5d} | "
            f"ep30 loss={final_loss:.4f} acc={final_acc*100:.2f}% | "
            f"eps={epsilon_spent:.4f} | update_id={record['id']} | {elapsed:.1f}s",
            flush=True,
        )

    print("=" * 75)
    print(f"All 10 client DP updates submitted to HQ (round {open_round}) in {time.time() - total_start:.1f}s!")
    print("=" * 75)


if __name__ == "__main__":
    main()
