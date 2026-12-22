import os
import sys
import logging

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))  # repo root, so `import rvc` works from any cwd

import datetime

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    tqdm = None

from rvc.lib.train import utils
from rvc.lib.logger import ColorFormatter, TqdmLoggingHandler


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOGGER_NAME = "rvc.train"
logger = logging.getLogger(LOGGER_NAME)


def setup_logger(model_dir, name=LOGGER_NAME):
    """Console (colored, tqdm-safe) + file (detailed) logger. Safe to call repeatedly."""
    log = logging.getLogger(name)
    if getattr(log, "_rvc_configured", False):
        return log

    log.setLevel(logging.INFO)
    log.propagate = False
    os.makedirs(model_dir, exist_ok=True)

    console = TqdmLoggingHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(
        ColorFormatter(
            "%(asctime)s | %(levelname)-7s | %(message)s",
            "%H:%M:%S",
            use_color=sys.stdout.isatty(),
        )
    )

    file_handler = logging.FileHandler(
        os.path.join(model_dir, "train.log"), mode="a", encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(processName)s | "
            "%(filename)s:%(lineno)d | %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )

    log.addHandler(console)
    log.addHandler(file_handler)
    log._rvc_configured = True
    return log


def format_seconds(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


# Exit code of the rank-0 training process when the final model was saved successfully.
# Any other exit code means the run failed or was interrupted.
EXIT_OK = 0
EXIT_FAILED = 1


def get_num_workers():
    """Return how many DataLoader worker processes to start.

    Training uses the "spawn" start method, so every worker is a fresh process that imports
    this whole module again. That costs several hundred MB of RAM per worker, which is enough
    to get the run killed by the out-of-memory killer on small machines. So never start more
    workers than there are CPU cores. People can still override the value with the
    RVC_NUM_WORKERS environment variable (0 loads the data inside the training process).
    """
    default = min(4, os.cpu_count() or 1)
    raw = os.environ.get("RVC_NUM_WORKERS", "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def describe_exit_code(code):
    """Turn a multiprocessing exit code into something a person can act on."""
    if code is None:
        return "still running"
    if code < 0:
        reason = "killed by signal %d" % -code
        if -code == 9:
            reason += " (usually the system ran out of memory)"
        return reason
    return "exit code %d" % code


def wait_for_training(children, log):
    """Wait for the training processes and return the exit code of this program.

    Rank 0 owns the run: it exits with EXIT_OK only after the final model was saved. If any
    process dies abnormally (crash, out of memory, killed), the whole run is stopped instead of
    leaving the other ranks blocked in a collective operation, and the failure is reported to
    whoever started this program.
    """
    rank0 = children[0]
    code = None
    while code is None:
        if rank0.exitcode is not None:
            code = EXIT_OK if rank0.exitcode == EXIT_OK else EXIT_FAILED
            if code != EXIT_OK:
                log.error(
                    "Training process (rank 0) stopped unexpectedly: %s",
                    describe_exit_code(rank0.exitcode),
                )
            break
        for rank, child in enumerate(children[1:], start=1):
            if child.exitcode not in (None, 0):
                log.error(
                    "Training process (rank %d) stopped unexpectedly: %s",
                    rank,
                    describe_exit_code(child.exitcode),
                )
                code = EXIT_FAILED
                break
        if code is None:
            sleep(1)

    # Rank 0 leaves through os._exit, so the other ranks never get a chance to finish by
    # themselves. Stop whatever is still running.
    for child in children:
        if child.is_alive():
            child.terminate()
    for child in children:
        child.join(timeout=10)
        if child.is_alive():
            child.kill()
            child.join()
    return code


hps = utils.get_hparams()
os.environ["CUDA_VISIBLE_DEVICES"] = hps.gpus.replace("-", ",")
n_gpus = len(hps.gpus.split("-"))
from random import randint, shuffle

import torch

try:
    import intel_extension_for_pytorch as ipex  # pylint: disable=import-error, unused-import

    if torch.xpu.is_available():
        from rvc.modules.ipex import ipex_init
        from rvc.modules.ipex.gradscaler import gradscaler_init
        from torch.xpu.amp import autocast

        GradScaler = gradscaler_init()
        ipex_init()
    else:
        from torch.cuda.amp import GradScaler, autocast
except Exception:
    from torch.cuda.amp import GradScaler, autocast

torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
from time import sleep
from time import time as ttime

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rvc.lib.infer_pack import commons
from rvc.lib.train.data_utils import (
    DistributedBucketSampler,
    TextAudioCollate,
    TextAudioCollateMultiNSFsid,
    TextAudioLoader,
    TextAudioLoaderMultiNSFsid,
)

if hps.version == "v1":
    from rvc.lib.infer_pack.models import MultiPeriodDiscriminator
    from rvc.lib.infer_pack.models import SynthesizerTrnMs256NSFsid as RVC_Model_f0
    from rvc.lib.infer_pack.models import (
        SynthesizerTrnMs256NSFsid_nono as RVC_Model_nof0,
    )
else:
    from rvc.lib.infer_pack.models import (
        SynthesizerTrnMs768NSFsid as RVC_Model_f0,
        SynthesizerTrnMs768NSFsid_nono as RVC_Model_nof0,
        MultiPeriodDiscriminatorV2 as MultiPeriodDiscriminator,
    )

from rvc.lib.train.losses import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from rvc.lib.train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from rvc.lib.train.process_ckpt import savee

global_step = 0


def to_float(value):
    """Convert a loss (tensor or plain number) to a Python float.

    The tensor is detached first: float() on a tensor that still requires grad raises a warning.
    """
    if torch.is_tensor(value):
        value = value.detach()
    return float(value)


class EpochRecorder:
    def __init__(self):
        self.last_time = ttime()

    def record(self):
        now_time = ttime()
        elapsed_time = now_time - self.last_time
        self.last_time = now_time
        elapsed_time_str = str(datetime.timedelta(seconds=elapsed_time))
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"[{current_time}] | ({elapsed_time_str})"


def main():
    n_gpus = torch.cuda.device_count()

    log = setup_logger(hps.model_dir)

    if torch.cuda.is_available() == False and torch.backends.mps.is_available() == True:
        n_gpus = 1
    if n_gpus < 1:
        # patch to unblock people without gpus. there is probably a better way.
        log.warning("No GPU detected: falling back to CPU, this may take a while")
        n_gpus = 1
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    children = []
    for i in range(n_gpus):
        subproc = mp.Process(
            target=run,
            args=(i, n_gpus, hps, log),
        )
        children.append(subproc)
        subproc.start()

    code = wait_for_training(children, log)
    if code != EXIT_OK:
        log.error("Training failed. See the messages above and %s", os.path.join(hps.model_dir, "train.log"))
    sys.exit(code)


def run(rank, n_gpus, hps, logger: logging.Logger):
    global global_step
    if rank == 0:
        # With "spawn" the handlers don't survive pickling, so configure again here.
        logger = setup_logger(hps.model_dir)
        logger.info("=" * 60)
        logger.info(
            "Training start | name=%s | version=%s | sr=%s | f0=%s | gpus=%d",
            hps.name,
            hps.version,
            hps.sample_rate,
            hps.if_f0,
            n_gpus,
        )
        logger.info(
            "batch_size=%s | total_epoch=%s | save_every_epoch=%s | fp16=%s",
            hps.train.batch_size,
            hps.total_epoch,
            hps.save_every_epoch,
            hps.train.fp16_run,
        )
        logger.info(hps)
        # utils.check_git_hash(hps.model_dir)
        writer = SummaryWriter(log_dir=hps.model_dir)
        writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

    dist.init_process_group(
        backend="gloo", init_method="env://", world_size=n_gpus, rank=rank
    )
    torch.manual_seed(hps.train.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

    if hps.if_f0 == 1:
        train_dataset = TextAudioLoaderMultiNSFsid(hps.data.training_files, hps.data)
    else:
        train_dataset = TextAudioLoader(hps.data.training_files, hps.data)
    train_sampler = DistributedBucketSampler(
        train_dataset,
        hps.train.batch_size * n_gpus,
        # [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200,1400],  # 16s
        [100, 200, 300, 400, 500, 600, 700, 800, 900],  # 16s
        num_replicas=n_gpus,
        rank=rank,
        shuffle=True,
    )
    # The workers can run out of shared memory or RAM. See get_num_workers() for how the count
    # is chosen and how to lower it.
    if hps.if_f0 == 1:
        collate_fn = TextAudioCollateMultiNSFsid()
    else:
        collate_fn = TextAudioCollate()
    num_workers = get_num_workers()
    loader_kwargs = {}
    if num_workers > 0:
        # persistent_workers and prefetch_factor are only valid together with worker processes.
        loader_kwargs.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(
        train_dataset,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        batch_sampler=train_sampler,
        **loader_kwargs,
    )
    if rank == 0:
        logger.info(
            "Dataset: %d samples | %d steps per epoch | %d data worker(s)",
            len(train_dataset),
            len(train_loader),
            num_workers,
        )
    if hps.if_f0 == 1:
        net_g = RVC_Model_f0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
            is_half=hps.train.fp16_run,
            sr=hps.sample_rate,
        )
    else:
        net_g = RVC_Model_nof0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
            is_half=hps.train.fp16_run,
        )
    if torch.cuda.is_available():
        net_g = net_g.cuda(rank)
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    if torch.cuda.is_available():
        net_d = net_d.cuda(rank)
    optim_g = torch.optim.AdamW(
        net_g.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    # net_g = DDP(net_g, device_ids=[rank], find_unused_parameters=True)
    # net_d = DDP(net_d, device_ids=[rank], find_unused_parameters=True)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        pass
    elif torch.cuda.is_available():
        net_g = DDP(net_g, device_ids=[rank])
        net_d = DDP(net_d, device_ids=[rank])
    else:
        net_g = DDP(net_g)
        net_d = DDP(net_d)

    resumed = False
    resume_error = None
    try:  # resume automatically if the checkpoints can be loaded
        d_path = utils.latest_checkpoint_path(hps.model_dir, "D_*.pth")
        g_path = utils.latest_checkpoint_path(hps.model_dir, "G_*.pth")
        # Open both files before touching the models. Otherwise an unreadable G checkpoint
        # would be found only after D was loaded, leaving a trained discriminator paired
        # with a fresh generator. mmap keeps this check cheap; a truncated file fails here.
        for checkpoint_path in (d_path, g_path):
            torch.load(
                checkpoint_path, map_location="cpu", mmap=True, weights_only=False
            )
        _, _, _, epoch_str = utils.load_checkpoint(d_path, net_d, optim_d)
        if rank == 0:
            logger.info("Loaded discriminator checkpoint")
        _, _, _, epoch_str = utils.load_checkpoint(g_path, net_g, optim_g)
        global_step = (epoch_str - 1) * len(train_loader)
        resumed = True
        if rank == 0:
            logger.info(
                "Resuming from epoch %d (global_step=%d)", epoch_str, global_step
            )
    except IndexError:
        pass  # there is no D_*.pth / G_*.pth file yet: this is a new run
    except Exception as error:
        # A checkpoint exists but cannot be used, for example because the file is truncated
        # (training was killed while it was being written) or belongs to another model.
        resume_error = error

    if not resumed:  # new run, or unusable checkpoints: start from the pretrained weights
        epoch_str = 1
        global_step = 0
        if rank == 0:
            if resume_error is None:
                logger.info("No checkpoint found, starting from epoch 1")
            else:
                logger.warning(
                    "Could not resume from the existing checkpoints (%s: %s). "
                    "Starting from epoch 1 instead.",
                    type(resume_error).__name__,
                    resume_error,
                )
        if hps.pretrainG != "":
            if rank == 0:
                logger.info("Loaded pretrained G: %s" % (hps.pretrainG))
            if hasattr(net_g, "module"):
                msg = net_g.module.load_state_dict(
                    torch.load(hps.pretrainG, map_location="cpu", weights_only=False)["model"]
                )  ##test: do not load the optimizer
            else:
                msg = net_g.load_state_dict(
                    torch.load(hps.pretrainG, map_location="cpu", weights_only=False)["model"]
                )  ##test: do not load the optimizer
            if rank == 0:
                logger.info(msg)
        if hps.pretrainD != "":
            if rank == 0:
                logger.info("Loaded pretrained D: %s" % (hps.pretrainD))
            if hasattr(net_d, "module"):
                msg = net_d.module.load_state_dict(
                    torch.load(hps.pretrainD, map_location="cpu", weights_only=False)["model"]
                )
            else:
                msg = net_d.load_state_dict(
                    torch.load(hps.pretrainD, map_location="cpu", weights_only=False)["model"]
                )
            if rank == 0:
                logger.info(msg)

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optim_d, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2
    )

    scaler = GradScaler(enabled=hps.train.fp16_run)

    cache = []
    for epoch in range(epoch_str, hps.train.epochs + 1):
        if rank == 0:
            train_and_evaluate(
                rank,
                epoch,
                hps,
                [net_g, net_d],
                [optim_g, optim_d],
                [scheduler_g, scheduler_d],
                scaler,
                [train_loader, None],
                logger,
                [writer, writer_eval],
                cache,
            )
        else:
            train_and_evaluate(
                rank,
                epoch,
                hps,
                [net_g, net_d],
                [optim_g, optim_d],
                [scheduler_g, scheduler_d],
                scaler,
                [train_loader, None],
                None,
                None,
                cache,
            )
        scheduler_g.step()
        scheduler_d.step()

    # The last epoch normally ends the process from inside train_and_evaluate() after the final
    # model was saved. Getting here means the loop ran out before total_epoch was reached.
    if rank == 0:
        logger.error(
            "The epoch loop ended before total_epoch=%s was reached (config epochs=%s). "
            "No final model was saved.",
            hps.total_epoch,
            hps.train.epochs,
        )
        sys.exit(EXIT_FAILED)


def train_and_evaluate(
    rank, epoch, hps, nets, optims, schedulers, scaler, loaders, logger, writers, cache
):
    net_g, net_d = nets
    optim_g, optim_d = optims
    train_loader, eval_loader = loaders
    if writers is not None:
        writer, writer_eval = writers

    train_loader.batch_sampler.set_epoch(epoch)
    global global_step

    net_g.train()
    net_d.train()

    # Prepare data iterator
    if hps.if_cache_data_in_gpu == True:
        # Use Cache
        data_iterator = cache
        if cache == []:
            # Make new cache
            for batch_idx, info in enumerate(train_loader):
                # Unpack
                if hps.if_f0 == 1:
                    (
                        phone,
                        phone_lengths,
                        pitch,
                        pitchf,
                        spec,
                        spec_lengths,
                        wave,
                        wave_lengths,
                        sid,
                    ) = info
                else:
                    (
                        phone,
                        phone_lengths,
                        spec,
                        spec_lengths,
                        wave,
                        wave_lengths,
                        sid,
                    ) = info
                # Load on CUDA
                if torch.cuda.is_available():
                    phone = phone.cuda(rank, non_blocking=True)
                    phone_lengths = phone_lengths.cuda(rank, non_blocking=True)
                    if hps.if_f0 == 1:
                        pitch = pitch.cuda(rank, non_blocking=True)
                        pitchf = pitchf.cuda(rank, non_blocking=True)
                    sid = sid.cuda(rank, non_blocking=True)
                    spec = spec.cuda(rank, non_blocking=True)
                    spec_lengths = spec_lengths.cuda(rank, non_blocking=True)
                    wave = wave.cuda(rank, non_blocking=True)
                    wave_lengths = wave_lengths.cuda(rank, non_blocking=True)
                # Cache on list
                if hps.if_f0 == 1:
                    cache.append(
                        (
                            batch_idx,
                            (
                                phone,
                                phone_lengths,
                                pitch,
                                pitchf,
                                spec,
                                spec_lengths,
                                wave,
                                wave_lengths,
                                sid,
                            ),
                        )
                    )
                else:
                    cache.append(
                        (
                            batch_idx,
                            (
                                phone,
                                phone_lengths,
                                spec,
                                spec_lengths,
                                wave,
                                wave_lengths,
                                sid,
                            ),
                        )
                    )
        else:
            # Load shuffled cache
            shuffle(cache)
    else:
        # Loader
        data_iterator = enumerate(train_loader)

    # Progress bar (rank 0 only)
    steps_per_epoch = len(train_loader)
    pbar = None
    if rank == 0 and tqdm is not None:
        pbar = tqdm(
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{hps.total_epoch}",
            unit="step",
            dynamic_ncols=True,
            leave=False,
            file=sys.stdout,
        )

    # Run steps
    epoch_start = ttime()
    epoch_recorder = EpochRecorder()
    for batch_idx, info in data_iterator:
        # Data
        ## Unpack
        if hps.if_f0 == 1:
            (
                phone,
                phone_lengths,
                pitch,
                pitchf,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = info
        else:
            phone, phone_lengths, spec, spec_lengths, wave, wave_lengths, sid = info
        ## Load on CUDA
        if (hps.if_cache_data_in_gpu == False) and torch.cuda.is_available():
            phone = phone.cuda(rank, non_blocking=True)
            phone_lengths = phone_lengths.cuda(rank, non_blocking=True)
            if hps.if_f0 == 1:
                pitch = pitch.cuda(rank, non_blocking=True)
                pitchf = pitchf.cuda(rank, non_blocking=True)
            sid = sid.cuda(rank, non_blocking=True)
            spec = spec.cuda(rank, non_blocking=True)
            spec_lengths = spec_lengths.cuda(rank, non_blocking=True)
            wave = wave.cuda(rank, non_blocking=True)
            # wave_lengths = wave_lengths.cuda(rank, non_blocking=True)

        # Calculate
        with autocast(enabled=hps.train.fp16_run):
            if hps.if_f0 == 1:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
            else:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, spec, spec_lengths, sid)
            mel = spec_to_mel_torch(
                spec,
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.mel_fmin,
                hps.data.mel_fmax,
            )
            y_mel = commons.slice_segments(
                mel, ids_slice, hps.train.segment_size // hps.data.hop_length
            )
            with autocast(enabled=False):
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.float().squeeze(1),
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )
            if hps.train.fp16_run == True:
                y_hat_mel = y_hat_mel.half()
            wave = commons.slice_segments(
                wave, ids_slice * hps.data.hop_length, hps.train.segment_size
            )  # slice

            # Discriminator
            y_d_hat_r, y_d_hat_g, _, _ = net_d(wave, y_hat.detach())
            with autocast(enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    y_d_hat_r, y_d_hat_g
                )
        optim_d.zero_grad()
        scaler.scale(loss_disc).backward()
        scaler.unscale_(optim_d)
        grad_norm_d = commons.clip_grad_value_(net_d.parameters(), None)
        scaler.step(optim_d)

        with autocast(enabled=hps.train.fp16_run):
            # Generator
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave, y_hat)
            with autocast(enabled=False):
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl
        optim_g.zero_grad()
        scaler.scale(loss_gen_all).backward()
        scaler.unscale_(optim_g)
        grad_norm_g = commons.clip_grad_value_(net_g.parameters(), None)
        scaler.step(optim_g)
        scaler.update()

        if rank == 0:
            if pbar is not None:
                pbar.update(1)

            if global_step % hps.train.log_interval == 0:
                lr = optim_g.param_groups[0]["lr"]
                # Amor For Tensorboard display
                if loss_mel > 75:
                    loss_mel = 75
                if loss_kl > 9:
                    loss_kl = 9

                # Converted only on log steps to avoid a GPU sync every step.
                # loss_mel and loss_kl may already be plain numbers after the clamping above.
                v_disc = to_float(loss_disc)
                v_gen = to_float(loss_gen)
                v_fm = to_float(loss_fm)
                v_mel = to_float(loss_mel)
                v_kl = to_float(loss_kl)

                logger.info(
                    "Epoch %d/%d [%3.0f%%] step=%d lr=%.2e | "
                    "disc=%.3f gen=%.3f fm=%.3f mel=%.3f kl=%.3f",
                    epoch,
                    hps.total_epoch,
                    100.0 * batch_idx / steps_per_epoch,
                    global_step,
                    lr,
                    v_disc,
                    v_gen,
                    v_fm,
                    v_mel,
                    v_kl,
                )
                if pbar is not None:
                    pbar.set_postfix(
                        step=global_step,
                        disc=f"{v_disc:.2f}",
                        gen=f"{v_gen:.2f}",
                        mel=f"{v_mel:.2f}",
                        kl=f"{v_kl:.2f}",
                        lr=f"{lr:.1e}",
                        refresh=False,
                    )

                scalar_dict = {
                    "loss/g/total": loss_gen_all,
                    "loss/d/total": loss_disc,
                    "learning_rate": lr,
                    "grad_norm_d": grad_norm_d,
                    "grad_norm_g": grad_norm_g,
                }
                scalar_dict.update(
                    {
                        "loss/g/fm": loss_fm,
                        "loss/g/mel": loss_mel,
                        "loss/g/kl": loss_kl,
                    }
                )

                scalar_dict.update(
                    {"loss/g/{}".format(i): v for i, v in enumerate(losses_gen)}
                )
                scalar_dict.update(
                    {"loss/d_r/{}".format(i): v for i, v in enumerate(losses_disc_r)}
                )
                scalar_dict.update(
                    {"loss/d_g/{}".format(i): v for i, v in enumerate(losses_disc_g)}
                )
                image_dict = {
                    "slice/mel_org": utils.plot_spectrogram_to_numpy(
                        y_mel[0].data.cpu().numpy()
                    ),
                    "slice/mel_gen": utils.plot_spectrogram_to_numpy(
                        y_hat_mel[0].data.cpu().numpy()
                    ),
                    "all/mel": utils.plot_spectrogram_to_numpy(
                        mel[0].data.cpu().numpy()
                    ),
                }
                utils.summarize(
                    writer=writer,
                    global_step=global_step,
                    images=image_dict,
                    scalars=scalar_dict,
                )
        global_step += 1
    # /Run steps

    if pbar is not None:
        pbar.close()

    if epoch % hps.save_every_epoch == 0 and rank == 0:
        if hps.if_latest == 0:
            utils.save_checkpoint(
                net_g,
                optim_g,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "G_{}.pth".format(global_step)),
            )
            utils.save_checkpoint(
                net_d,
                optim_d,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "D_{}.pth".format(global_step)),
            )
        else:
            utils.save_checkpoint(
                net_g,
                optim_g,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "G_{}.pth".format(2333333)),
            )
            utils.save_checkpoint(
                net_d,
                optim_d,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "D_{}.pth".format(2333333)),
            )
        logger.info("Saved checkpoint at epoch %d (step %d)", epoch, global_step)
        if rank == 0 and hps.save_every_weights == "1":
            if hasattr(net_g, "module"):
                ckpt = net_g.module.state_dict()
            else:
                ckpt = net_g.state_dict()
            logger.info(
                "saving ckpt %s_e%s:%s"
                % (
                    hps.name,
                    epoch,
                    savee(
                        ckpt,
                        hps.sample_rate,
                        hps.if_f0,
                        hps.name + "_e%s_s%s" % (epoch, global_step),
                        epoch,
                        hps.version,
                        hps,
                    ),
                )
            )

    if rank == 0:
        epoch_time = ttime() - epoch_start
        remaining = max(hps.total_epoch - epoch, 0)
        logger.info(
            "====> Epoch %d/%d done | %s | ETA %s",
            epoch,
            hps.total_epoch,
            epoch_recorder.record(),
            format_seconds(epoch_time * remaining),
        )
    if epoch >= hps.total_epoch and rank == 0:
        logger.info("Training is done. The program is closed.")

        if hasattr(net_g, "module"):
            ckpt = net_g.module.state_dict()
        else:
            ckpt = net_g.state_dict()
        result = savee(
            ckpt, hps.sample_rate, hps.if_f0, hps.name, epoch, hps.version, hps
        )
        if result == "Success.":
            logger.info("Saved final model: assets/weights/%s.pth", hps.name)
            exit_code = EXIT_OK
        else:
            # savee() returns the traceback as text instead of raising.
            logger.error("Could not save the final model:\n%s", result)
            exit_code = EXIT_FAILED
        if writers is not None:
            writer.flush()
            writer_eval.flush()
        logging.shutdown()  # os._exit below skips the normal flush of the log handlers
        sleep(1)
        # os._exit also stops the persistent DataLoader workers, which would otherwise keep
        # this process alive. The exit code tells wait_for_training() how the run ended.
        os._exit(exit_code)


if __name__ == "__main__":
    # CUDA needs "spawn" for the worker processes. force=True because a library imported earlier
    # (or the environment) may already have fixed the start method, and a plain call then raises
    # "RuntimeError: context has already been set".
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()