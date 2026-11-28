"""Unified experiment runner: A/B/C are just RunConfig presets."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from optizip.data import JsonlTextDataset, collate
from optizip.eval import evaluate_prefix_modes
from optizip.models import (
    AdapterSpec,
    QwenPrefixLM,
    apply_adapters,
    load_backbone,
)
from optizip.train.bundle import (
    load_lora_state as load_lora_component,
    load_payload,
    load_prefix_state,
    save_bundle,
    save_legacy_compressor,
    save_lora_adapters,
    spec_from_payload,
)
from optizip.train.objectives import compute_loss
from optizip.train.policy import TrainablePolicy
from optizip.train.recipe import Phase, RunConfig, RunResult


class _Logger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {message}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------
def _seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _output_dir(config: RunConfig) -> Path:
    if config.output_dir:
        return Path(config.output_dir)
    return Path(config.artifact_root) / config.family / config.variant / config.run_name


def _load_tokenizer(config: RunConfig):
    if config.tokenizer_factory is not None:
        return config.tokenizer_factory()
    return AutoTokenizer.from_pretrained(
        config.model, trust_remote_code=config.trust_remote_code
    )


def _adapter_spec(config: RunConfig) -> AdapterSpec:
    return AdapterSpec(
        enabled=config.lora,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
        layers=config.lora_layers,
        targets=tuple(config.lora_targets),
        include_ffn=config.lora_include_ffn,
    )


def _build_model(config: RunConfig, logger: _Logger) -> QwenPrefixLM:
    if config.compile:
        logger("compile=True demandé ; non appliqué dans cette version")

    if config.backbone_factory is not None:
        backbone = config.backbone_factory()
    else:
        dtype = getattr(torch, config.backbone_dtype)
        backbone = load_backbone(
            config.model,
            dtype=dtype,
            device=config.device,
            dequantize=config.dequantize,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
            strip_quant=config.strip_quant_wrappers,
        )

    prefix_dtype = getattr(torch, config.prefix_dtype) if config.prefix_dtype else None
    model = QwenPrefixLM(
        backbone,
        n_blocks=config.n_blocks,
        kernel_size=config.kernel_size,
        mid_channels=config.mid_channels,
        norm_groups=1,
        use_projector=config.use_projector,
        projector_mid=config.projector_mid,
        use_separator=config.use_separator,
        prefix_dtype=prefix_dtype,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    if config.hidden is not None and config.hidden != model.hidden:
        raise ValueError(
            f"config.hidden={config.hidden} != backbone hidden={model.hidden}"
        )
    if config.lora:
        spec = _adapter_spec(config)
        n_modules = apply_adapters(model.backbone, spec)
        model._adapter_spec = spec  # type: ignore[attr-defined]
        logger(
            f"lora: {n_modules} modules wrapped | rank={spec.rank} "
            f"alpha={spec.alpha} layers={spec.layer_indices()} "
            f"targets={spec.effective_targets()}"
        )
    return model


def _spec_matches(stored: AdapterSpec, current: AdapterSpec) -> bool:
    return (
        stored.rank == current.rank
        and stored.alpha == current.alpha
        and stored.dropout == current.dropout
        and stored.layer_indices() == current.layer_indices()
        and stored.effective_targets() == current.effective_targets()
    )


def _load_checkpoint(
    path: str,
    model: QwenPrefixLM,
    config: RunConfig,
    logger: _Logger,
    *,
    label: str,
) -> dict[str, Any]:
    payload = load_payload(path)
    state, spec = load_prefix_state(payload, components=config.init_components)
    if spec is not None and config.strict_spec:
        current = model.compressor.spec
        if spec != current:
            raise ValueError(
                f"{label}: checkpoint spec differs from the current config.\n"
                f"  checkpoint={spec}\n  current={current}\n"
                f"Use strict_spec=False to load anyway (shapes must still match)."
            )
    model.compressor.load_state_dict(state)
    logger(f"{label}: loaded prefix from {path}")

    if config.lora:
        lora_state, lora_spec_data = load_lora_component(payload)
        if lora_state is None:
            logger(f"{label}: no LoRA component in {path}; adapters start at zero")
        else:
            if lora_spec_data is not None and config.strict_spec:
                stored = AdapterSpec.from_dict({**lora_spec_data, "enabled": True})
                current = _adapter_spec(config)
                if not _spec_matches(stored, current):
                    raise ValueError(
                        f"{label}: LoRA spec differs from the current config.\n"
                        f"  checkpoint={stored.to_dict()}\n  current={current.to_dict()}\n"
                        f"Use strict_spec=False to load anyway (shapes must still match)."
                    )
            model.load_lora_state_dict(lora_state)
            logger(f"{label}: loaded LoRA adapters from {path}")
    return payload


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    return 0


def _make_loaders(config: RunConfig, tokenizer):
    pad = _pad_id(tokenizer)
    train_dataset = JsonlTextDataset(
        config.train_data,
        tokenizer,
        context_tokens=config.context_tokens,
        continuation_tokens=config.continuation_tokens,
        shuffle_buffer=config.shuffle_buffer,
        seed=config.seed,
        take=config.take,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        collate_fn=lambda batch: collate(batch, pad),
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    val_loader = None
    if config.val_data:
        eval_take = config.eval_take or (
            max(config.eval_batches, config.eval_max_batches) * config.eval_batch_size
        )
        val_dataset = JsonlTextDataset(
            config.val_data,
            tokenizer,
            context_tokens=config.context_tokens,
            continuation_tokens=config.continuation_tokens,
            shuffle_buffer=0,
            seed=config.seed,
            take=eval_take,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            collate_fn=lambda batch: collate(batch, pad),
            num_workers=0,
        )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# evaluation / checkpoints
# ---------------------------------------------------------------------------
def _evaluate(model, val_loader, config: RunConfig, logger: _Logger, *, max_batches: int):
    if val_loader is None:
        return None
    model.eval()
    results = evaluate_prefix_modes(
        model,
        val_loader,
        config.eval_modes,
        target_len=model.compressor.output_length(config.context_tokens),
        max_batches=max_batches,
    )
    model.train()
    logger(f"eval: {json.dumps(results, sort_keys=True)}")
    return results


def _save_checkpoint(
    model: QwenPrefixLM,
    config: RunConfig,
    out_dir: Path,
    *,
    step: int,
    phase: Phase,
    logger: _Logger,
    optimizer=None,
    scheduler=None,
    name: str | None = None,
    final: bool = False,
) -> Path:
    path = out_dir / (name or f"checkpoint_step_{step:06d}.pt")

    components: dict[str, Any] = {"prefix": model.compressor.state_dict()}
    adapter_spec = None
    lora_state = None
    spec_obj = getattr(model, "_adapter_spec", None)
    if spec_obj is not None:
        lora_state = model.lora_state_dict()
        adapter_spec = spec_obj.to_dict()
        components["lora"] = lora_state

    def _save(target: Path) -> None:
        save_bundle(
            target,
            prefix=model.compressor,
            spec=model.compressor.spec,
            config=config.to_manifest(),
            optimizer=optimizer if config.save_optimizer else None,
            scheduler=scheduler if config.save_optimizer else None,
            step=step,
            phase=phase.name,
            components=components,
            adapter_spec=adapter_spec,
            lineage={"init_from": config.init_from, "resume_from": config.resume_from},
        )

    _save(path)
    if final:
        _save(out_dir / "checkpoint.pt")
        if lora_state is not None:
            save_lora_adapters(
                out_dir / "lora_adapters_final.pt",
                state=lora_state,
                spec=adapter_spec,
            )
        save_legacy_compressor(
            out_dir / "compressor_final.pt",
            prefix=model.compressor,
            spec=model.compressor.spec,
        )
    if lora_state is not None:
        save_lora_adapters(
            out_dir / "lora_adapters.pt",
            state=lora_state,
            spec=adapter_spec,
        )
    logger(f"checkpoint -> {path}")
    return path


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _make_scheduler(config: RunConfig, optimizer, total_steps: int, last_epoch: int = -1):
    if last_epoch >= 0:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
    warmup = int(total_steps * config.warmup_ratio)
    if config.schedule == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup,
            num_training_steps=total_steps,
            last_epoch=last_epoch,
        )
    if config.schedule == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup,
            num_training_steps=total_steps,
            last_epoch=last_epoch,
        )
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda _: 1.0, last_epoch=last_epoch
    )


def _record_history(out_dir: Path, history: list[dict[str, Any]], record: dict[str, Any]) -> None:
    history.append(record)
    with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _train_phase(
    model: QwenPrefixLM,
    train_loader,
    val_loader,
    config: RunConfig,
    phase: Phase,
    phase_index: int,
    out_dir: Path,
    logger: _Logger,
    resume_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if phase.max_steps == 0:
        logger(f"phase {phase.name!r}: max_steps=0, phase skipped")
        return {
            "phase": phase.name,
            "index": phase_index,
            "steps": 0,
            "last_loss": None,
            "val": None,
            "history": [],
        }

    policy = TrainablePolicy(
        train_prefix=phase.train_prefix, train_lora=phase.train_lora
    )
    trainable = policy.apply(model)
    if not trainable:
        raise RuntimeError(f"phase {phase.name!r}: no trainable parameters")

    lr_prefix = phase.lr_prefix if phase.lr_prefix is not None else config.lr_prefix
    lr_lora = phase.lr_lora if phase.lr_lora is not None else config.lr_lora
    groups = policy.param_groups(
        model,
        lr_prefix=lr_prefix,
        lr_projector=config.lr_projector,
        lr_separator=config.lr_separator,
        lr_lora=lr_lora,
        weight_decay=config.weight_decay,
    )
    if config.optimizer != "adamw":
        raise NotImplementedError(f"optimizer={config.optimizer!r} is not implemented yet")
    optimizer = torch.optim.AdamW(
        groups,
        lr=lr_prefix,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    total_steps = max(1, phase.max_steps)
    resume_step = (
        int(resume_payload.get("step", 0))
        if resume_payload is not None and phase_index == 0
        else 0
    )
    # On an extended run, restart the schedule on the new horizon.  Passing
    # ``resume_step - 1`` makes the scheduler's initial step land exactly on
    # ``resume_step`` after its constructor advances once.
    scheduler = _make_scheduler(
        config,
        optimizer,
        total_steps,
        last_epoch=resume_step - 1 if resume_step > 0 else -1,
    )
    step = resume_step

    if resume_payload is not None and phase_index == 0:
        if resume_payload.get("optimizer") and config.save_optimizer:
            try:
                optimizer.load_state_dict(resume_payload["optimizer"])
            except (ValueError, KeyError) as exc:
                logger(f"resume: optimizer state ignored ({exc})")
        logger(f"resume: step={step} (scheduler restarted on the new horizon)")

    eval_every = phase.eval_every if phase.eval_every is not None else config.eval_every
    save_every = phase.save_every if phase.save_every is not None else config.save_every
    n_trainable = sum(p.numel() for p in trainable)
    logger(
        f"phase {phase.name!r}: objective={phase.objective} "
        f"trainable={n_trainable:,} lr_prefix={lr_prefix:g} "
        f"steps={phase.max_steps}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    last_loss = None
    fixed_batches: list[dict] | None = None
    phase_eval = None
    history: list[dict[str, Any]] = []
    start = time.time()

    for epoch in itertools.count(1):
        for batch in train_loader:
            if config.overfit_batches:
                if fixed_batches is None:
                    fixed_batches = []
                if len(fixed_batches) < config.overfit_batches:
                    fixed_batches.append(batch)
                batch = fixed_batches[micro % len(fixed_batches)]

            loss, _ = compute_loss(
                model, batch, phase.objective, phase.reconstruction_target
            )
            (loss / config.grad_accum).backward()
            last_loss = float(loss.item())
            micro += 1

            if micro % config.grad_accum != 0:
                continue

            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if config.log_every and step % config.log_every == 0:
                elapsed = time.time() - start
                record = {
                    "step": step,
                    "train_loss": last_loss,
                    "train_ppl": math.exp(min(last_loss, 20)),
                    "lr": scheduler.get_last_lr()[0],
                    "step_per_s": (step - resume_step) / max(elapsed, 1e-9),
                }
                _record_history(out_dir, history, record)
                logger(
                    f"step {step}/{phase.max_steps} | loss {last_loss:.4f} "
                    f"| ppl {record['train_ppl']:.2f} "
                    f"| lr {record['lr']:.2e} "
                    f"| {record['step_per_s']:.2f} step/s"
                )

            if eval_every and step % eval_every == 0:
                phase_eval = _evaluate(
                    model, val_loader, config, logger, max_batches=config.eval_batches
                )
                if phase_eval is not None:
                    _record_history(
                        out_dir, history, {"step": step, "eval": phase_eval}
                    )

            if save_every and step % save_every == 0:
                _save_checkpoint(
                    model,
                    config,
                    out_dir,
                    step=step,
                    phase=phase,
                    logger=logger,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )

            if step >= phase.max_steps:
                _save_checkpoint(
                    model,
                    config,
                    out_dir,
                    step=step,
                    phase=phase,
                    logger=logger,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    name=f"phase_{phase_index:02d}_{phase.name}.pt",
                    final=True,
                )
                return {
                    "phase": phase.name,
                    "index": phase_index,
                    "steps": step,
                    "last_loss": last_loss,
                    "val": phase_eval,
                    "history": history,
                }

        logger(f"epoch {epoch} terminé ({step} steps)")


# ---------------------------------------------------------------------------
# manifest / entrypoint
# ---------------------------------------------------------------------------
def _git_sha(config: RunConfig) -> str | None:
    if not config.record_git_sha:
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).strip()
    except Exception:
        return None


def _write_manifest(
    config: RunConfig,
    out_dir: Path,
    metrics: list[dict[str, Any]],
    eval_results: dict[str, Any] | None,
) -> dict[str, Any]:
    try:
        import transformers

        transformers_version = transformers.__version__
    except Exception:
        transformers_version = None
    manifest = {
        "family": config.family,
        "variant": config.variant,
        "run_name": config.run_name,
        "config": config.to_manifest(),
        "git_sha": _git_sha(config),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "metrics": metrics,
        "eval": eval_results,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def run(config: RunConfig) -> RunResult:
    if config.init_from and config.resume_from:
        raise ValueError("init_from and resume_from are mutually exclusive")
    if config.bootstrap_samples:
        raise NotImplementedError("bootstrap confidence intervals are not wired yet")
    if config.save_per_sample_nll:
        raise NotImplementedError("save_per_sample_nll is not wired yet")

    out_dir = _output_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _Logger(out_dir / "train.log")
    try:
        logger(f"args: {json.dumps(config.to_manifest(), sort_keys=True)}")
        _seed_everything(config.seed, config.deterministic)

        tokenizer = _load_tokenizer(config)
        model = _build_model(config, logger)
        resume_payload = None
        if config.resume_from:
            resume_payload = _load_checkpoint(
                config.resume_from, model, config, logger, label="resume"
            )
        elif config.init_from:
            _load_checkpoint(
                config.init_from, model, config, logger, label="init"
            )

        train_loader, val_loader = _make_loaders(config, tokenizer)

        if config.dry_run:
            batch = next(iter(train_loader))
            model.train()
            loss, _ = compute_loss(
                model,
                batch,
                config.phases[0].objective,
                config.phases[0].reconstruction_target,
            )
            loss.backward()
            logger(f"dry-run loss: {loss.item():.4f}")
            manifest = _write_manifest(config, out_dir, [], None)
            return RunResult(
                run_dir=out_dir,
                checkpoint=None,
                metrics={"phases": []},
                eval=None,
                manifest=manifest,
            )

        metrics: list[dict[str, Any]] = []
        if config.mode in {"train", "train_eval"}:
            model.train()
            for index, phase in enumerate(config.phases):
                metrics.append(
                    _train_phase(
                        model,
                        train_loader,
                        val_loader,
                        config,
                        phase,
                        index,
                        out_dir,
                        logger,
                        resume_payload=resume_payload,
                    )
                )
                resume_payload = None

        eval_results = None
        if config.mode in {"eval", "train_eval"}:
            eval_results = _evaluate(
                model, val_loader, config, logger, max_batches=config.eval_max_batches
            )
            if eval_results is not None:
                (out_dir / "eval.json").write_text(
                    json.dumps(eval_results, indent=2), encoding="utf-8"
                )

        manifest = _write_manifest(config, out_dir, metrics, eval_results)
        checkpoint = out_dir / "checkpoint.pt"
        return RunResult(
            run_dir=out_dir,
            checkpoint=checkpoint if checkpoint.exists() else None,
            metrics={"phases": metrics},
            eval=eval_results,
            manifest=manifest,
        )
    finally:
        logger.close()


def run_experiment(**kwargs) -> RunResult:
    """Flat entrypoint: ``run_experiment(**params)`` with the documented args."""
    return run(RunConfig(**kwargs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an optizip experiment")
    parser.add_argument(
        "--preset", choices=["prefix_only", "prefix_lora", "capacity_recon"]
    )
    parser.add_argument("--config", help="JSON file describing a RunConfig")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="override a RunConfig field, e.g. --set n_blocks=4",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config = RunConfig(**data)
    else:
        from optizip.presets import capacity_recon, prefix_lora, prefix_only

        factories = {
            "prefix_only": prefix_only,
            "prefix_lora": prefix_lora,
            "capacity_recon": capacity_recon,
        }
        config = factories[args.preset or "prefix_only"]()

    overrides: dict[str, Any] = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = json.loads(value)
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.dry_run:
        overrides["dry_run"] = True
    if overrides:
        config = replace(config, **overrides)

    result = run(config)
    print(
        json.dumps(
            {
                "run_dir": str(result.run_dir),
                "checkpoint": str(result.checkpoint) if result.checkpoint else None,
                "eval": result.eval,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
