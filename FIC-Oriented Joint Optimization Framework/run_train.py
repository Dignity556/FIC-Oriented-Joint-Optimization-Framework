from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import config
from models.hgt_encoder import HGTEncoder
from models.policy_evaluator import PolicyEvaluator
from models.policy_generator import PolicyGenerator
from training.model_only_train import (
    ModelOnlyDataFactory,
    pretrain_generator_supervised,
    train_evaluator_supervised,
    train_joint_model_only,
)


def build_models(device: torch.device):
    encoder = HGTEncoder(
        hidden_channels=config.model.hidden_channels,
        out_channels=config.model.out_channels,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=config.model.encoder_dropout,
    ).to(device)

    generator = PolicyGenerator(
        graph_embed_dim=config.model.out_channels,
        hidden_dim=config.model.gen_hidden_dim,
        max_seq_len=config.model.max_seq_len,
        num_types=config.model.num_types,
        num_targets=config.model.num_targets,
        num_amplitudes=config.model.num_amplitudes,
        dropout=config.model.gen_dropout,
    ).to(device)

    evaluator = PolicyEvaluator(
        graph_embed_dim=config.model.out_channels,
        hidden_dim=config.model.eval_hidden_dim,
        num_types=config.model.num_types,
        num_targets=config.model.num_targets,
        num_amplitudes=config.model.num_amplitudes,
        max_seq_len=config.model.max_seq_len,
        dropout=config.model.eval_dropout,
    ).to(device)
    return encoder, generator, evaluator


def save_checkpoints(encoder, generator, evaluator, checkpoint_dir: Path, suffix: str) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), checkpoint_dir / f"encoder_{suffix}.pth")
    torch.save(generator.state_dict(), checkpoint_dir / f"generator_{suffix}.pth")
    torch.save(evaluator.state_dict(), checkpoint_dir / f"evaluator_{suffix}.pth")


def run(args: argparse.Namespace) -> None:
    project_dir = Path(__file__).resolve().parent
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = project_dir / checkpoint_dir
    config.path.checkpoint_dir = str(checkpoint_dir)
    config.ensure_dirs()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    encoder, generator, evaluator = build_models(device)
    data_factory = ModelOnlyDataFactory(
        num_targets=config.model.num_targets,
        num_amplitudes=config.model.num_amplitudes,
        max_seq_len=config.model.max_seq_len,
        device=device,
    )

    if args.mode in {"smoke", "all", "pretrain-generator"}:
        gen_loss = pretrain_generator_supervised(
            encoder,
            generator,
            data_factory,
            steps=args.generator_steps if args.mode != "smoke" else 2,
            lr=args.lr,
        )
        print(f"generator_pretrain_loss={gen_loss:.4f}")

    if args.mode in {"smoke", "all", "train-evaluator"}:
        eval_loss = train_evaluator_supervised(
            encoder,
            evaluator,
            data_factory,
            steps=args.evaluator_steps if args.mode != "smoke" else 2,
            lr=args.lr,
        )
        print(f"evaluator_loss={eval_loss:.4f}")

    if args.mode in {"smoke", "all", "joint"}:
        losses = train_joint_model_only(
            encoder,
            generator,
            evaluator,
            data_factory,
            steps=args.joint_steps if args.mode != "smoke" else 2,
            lr=args.lr,
        )
        print(
            f"joint_generator_loss={losses['generator_loss']:.4f}, "
            f"joint_evaluator_loss={losses['evaluator_loss']:.4f}"
        )

    save_checkpoints(encoder, generator, evaluator, checkpoint_dir, args.mode)
    print(f"Model-only training completed. Checkpoints written to {checkpoint_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the model-only FIC-FPGN framework.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "pretrain-generator", "train-evaluator", "joint", "all"],
        default="smoke",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--generator-steps", type=int, default=100)
    parser.add_argument("--evaluator-steps", type=int, default=100)
    parser.add_argument("--joint-steps", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
