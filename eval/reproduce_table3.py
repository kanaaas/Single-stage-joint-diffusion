"""
eval/reproduce_table3.py

Reproduces the preprint's Table 3 ("Irradiance recovered from future sky
frames by two readers"; Table 3 of the ResearchGate preprint): the RMSE of
the frozen U-Net regressor applied to several kinds of frames, and of the
proposed model's own irradiance head, on the 1998-window matched test subset.

    Frames read                                         Read by          paper
    true future frames                                  frozen U-Net      63.5
    VAE reconstruction of the true frames               frozen U-Net      80.1
    last input frame repeated (persistence)             frozen U-Net     127.9
    generated frames: one member                        frozen U-Net     150.8
    generated frames: mean of ten members               frozen U-Net     132.2
    denoised estimate of the future sky: one member     irradiance head  134.6
    denoised estimate of the future sky: mean of ten    irradiance head  104.1

Where each row comes from:
  * rows 1-3 are computed here, on the GPU, from the local SIRTA data, the
    frozen regressor (weights/frozen_regressor.pth) and the proposed model's
    own fine-tuned VAE (vae_state_dict inside
    weights/proposed_joint_future_sky_seed1_ep0959.pth);
  * rows 4-5 read `ens_ghi` from a regenerated proposed-model run
    (`python eval/reproduce_comparison.py --mode regenerate --rows propFuture`),
    found automatically under results/ or given with --regen-npz; skipped
    (NOT RUN) if no such run exists yet;
  * rows 6-7 read `S` from the stored forecasts
    (prediction_samples/predictions_db/propFuture.npz).

RMSE convention (the paper's Eq. (11), as in eval/score.py): one square root
over every sample and horizon ("pooled"). "Mean of ten" is the pooled RMSE of
the mean of the ten per-member forecasts; "one member" is one square root over
every sample, member and horizon together (checked against the paper: this
gives its 134.6, while averaging ten per-member RMSEs gives 134.3).

Frames are fed to the regressor exactly as Text2ImageJoint.forecast() feeds
generated frames: uint8 -> normalize_frames() -> [-1, 1] -> (x/2+0.5)*255.

The VAE reconstruction encodes with the deterministic latent_dist.mode()
(checked against the paper: this gives its 80.1, while latent_dist.sample()
gives 80.5). The sampled variant is printed alongside, seeded by --vae-seed.

Usage:
    python eval/reproduce_table3.py [--regen-npz PATH] [--batch-size 256]
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader.sirta_dataset import SeqDataset_SIRTA                      # noqa: E402
from models.common.frame_utils import normalize_frames                     # noqa: E402
from models.common.unet_regressor import Model as Unet_regressor           # noqa: E402
from eval.reproduce_comparison import _canonical_test_ids, fmt_ref         # noqa: E402

CONFIG = "configs/joint_x0hat_seed1.yaml"
PROPOSED_CKPT = "weights/proposed_joint_future_sky_seed1_ep0959.pth"
STORED_NPZ = "prediction_samples/predictions_db/propFuture.npz"
REGEN_GLOB = "results/Text2ImageJoint-X0HAT*/*/checkpoints/text2imagejoint_forecast_stats.npz"

# (key, frames read, read by, paper value)
ROWS = [
    ("true",      "true future frames",                                 "frozen U-Net",     63.5),
    ("vae",       "VAE reconstruction of the true frames",              "frozen U-Net",     80.1),
    ("persist",   "last input frame repeated (persistence)",            "frozen U-Net",    127.9),
    ("gen_one",   "generated frames: one member",                       "frozen U-Net",    150.8),
    ("gen_mean",  "generated frames: mean of ten members",              "frozen U-Net",    132.2),
    ("head_one",  "denoised estimate of the future sky: one member",    "irradiance head", 134.6),
    ("head_mean", "denoised estimate of the future sky: mean of ten",   "irradiance head", 104.1),
]
TOL = 0.05  # the paper prints one decimal


def pooled_rmse(pred, gt):
    return float(np.sqrt(np.mean((np.asarray(pred, np.float64) - gt) ** 2)))


def member_scores(members, gt):
    """members [N,M,H] -> (one member, mean of members).

    "One member" is one square root over every sample, member and horizon,
    i.e. the RMS error of a single member drawn at random. This is the
    convention that reproduces the paper's 134.6; the mean of the ten
    per-member pooled RMSEs gives 134.3 instead."""
    members = np.asarray(members, np.float64)
    one = pooled_rmse(members, gt[:, None, :])
    return one, pooled_rmse(members.mean(axis=1), gt)


def to_regressor_input(frames_m11):
    """[-1,1] frames -> the 0..255 float input forecast() gives the regressor."""
    return (frames_m11.float() / 2 + 0.5) * 255


def load_test_windows(config):
    """The 1998 canonical windows, in canonical order, matched by test_id
    (the same identity eval/reproduce_comparison.py uses)."""
    ds = SeqDataset_SIRTA(config, torch.device("cpu"), mode="test",
                          attribute_list=["label", "image", "feature"])
    n = len(ds.data["ref_y"])
    id_to_idx = {fmt_ref(np.asarray(ds.data["ref_y"][i])[0]).replace("T", " "): i for i in range(n)}
    canonical_id, _ = _canonical_test_ids()
    missing = [t for t in canonical_id if t not in id_to_idx]
    if missing:
        raise SystemExit("%d of the 1998 canonical test windows are missing from the local data "
                         "(first: %s); Table 3 is defined on all 1998." % (len(missing), missing[0]))
    idx = [id_to_idx[t] for t in canonical_id]
    image_x = np.stack([np.asarray(ds.data["image_x"][i]) for i in idx])          # [N,8,3,64,64] uint8
    image_y = np.stack([np.asarray(ds.data["image_y"][i]) for i in idx])
    gt = np.stack([np.asarray(ds.data["label_y"][i])[:, 0].astype(np.float32) for i in idx])
    return image_x, image_y, gt.astype(np.float64)


@torch.no_grad()
def regress(regressor, frames_u8, device, batch_size):
    """frames_u8 [N,T,3,H,W] uint8 -> GHI [N,T]."""
    N, T = frames_u8.shape[:2]
    flat = frames_u8.reshape(N * T, *frames_u8.shape[2:])
    out = []
    for s in range(0, len(flat), batch_size):
        x = normalize_frames(torch.from_numpy(flat[s:s + batch_size]).to(device))
        out.append(regressor(to_regressor_input(x)).reshape(-1).cpu())
    return torch.cat(out).numpy().astype(np.float64).reshape(N, T)


@torch.no_grad()
def regress_vae_recon(regressor, vae, frames_u8, device, batch_size, use_mode, seed):
    from models.Text2ImageJoint_utils.conditional_ddpm_base import decode
    N, T = frames_u8.shape[:2]
    flat = frames_u8.reshape(N * T, *frames_u8.shape[2:])
    gen = torch.Generator(device=device).manual_seed(seed)
    sf = vae.config.scaling_factor
    out = []
    for s in range(0, len(flat), batch_size):
        x = normalize_frames(torch.from_numpy(flat[s:s + batch_size]).to(device))
        dist = vae.encode(x).latent_dist
        lat = (dist.mode() if use_mode else dist.sample(generator=gen)) * sf
        recon = decode(vae, lat)                                                    # [-1,1], clipped
        out.append(regressor(to_regressor_input(recon)).reshape(-1).cpu())
    return torch.cat(out).numpy().astype(np.float64).reshape(N, T)


def build_regressor(config, device):
    rcfg = dict(config["Regressor"])
    rcfg["image_resize"] = config["ImageSequence"]["image_resize"]
    reg = Unet_regressor(rcfg)
    reg.model.load_state_dict(torch.load(rcfg["ckpt_path"], map_location=device,
                                         weights_only=False)["state_dict"])
    reg.model.to(device).eval()
    return reg


def build_vae(config, device):
    from models.Text2ImageJoint_utils.models import get_vae
    vae = get_vae(pretrained=True, config=config["Text2ImageJoint"]["Network"])
    ckpt = torch.load(PROPOSED_CKPT, map_location="cpu", weights_only=False)
    vae.load_state_dict(ckpt["vae_state_dict"])
    del ckpt
    return vae.to(device).eval()


def find_regen_npz(path_arg):
    if path_arg:
        return path_arg
    matches = [p for p in glob.glob(REGEN_GLOB)
               if str(np.load(p, allow_pickle=True)["arm"]) == "x0hat"
               and not bool(np.load(p, allow_pickle=True)["oracle_scalar_eval"])]
    return max(matches, key=os.path.getmtime) if matches else None


def main():
    ap = argparse.ArgumentParser(description="Reproduce the preprint's Table 3.")
    ap.add_argument("--regen-npz", default=None,
                    help="text2imagejoint_forecast_stats.npz from a regenerated propFuture run "
                         "(default: newest under results/)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--vae-seed", type=int, default=1)
    ap.add_argument("--skip-gpu-rows", action="store_true",
                    help="only score the npz-based rows (no data loading, no GPU)")
    args = ap.parse_args()

    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    got, notes = {}, {}

    # ---- rows 6-7: irradiance head, from the stored forecasts ------------------ #
    stored = np.load(STORED_NPZ, allow_pickle=True)
    gt = None
    if not args.skip_gpu_rows:
        print(">>>> loading the 1998 test windows from local SIRTA data ...")
        image_x, image_y, gt = load_test_windows(config)
        print(">>>> %d windows, frames %s" % (len(gt), image_y.shape[1:]))

    if gt is None:
        # Ground truth is needed for every row; without the data, use the
        # regenerated run's own GT (identical values, checked below when both exist).
        regen = find_regen_npz(args.regen_npz)
        if regen is None:
            raise SystemExit("--skip-gpu-rows needs a regenerated run for its ground truth.")
        gt = np.load(regen, allow_pickle=True)["GT"].astype(np.float64)

    got["head_one"], got["head_mean"] = member_scores(stored["S"], gt)

    # ---- rows 1-3: frozen U-Net on reference frames ---------------------------- #
    if not args.skip_gpu_rows:
        print(">>>> device: %s" % device)
        regressor = build_regressor(config, device)

        got["true"] = pooled_rmse(regress(regressor, image_y, device, args.batch_size), gt)

        persist = np.repeat(image_x[:, -1:], image_y.shape[1], axis=1)          # last input frame x8
        got["persist"] = pooled_rmse(regress(regressor, persist, device, args.batch_size), gt)

        vae = build_vae(config, device)
        got["vae"] = pooled_rmse(regress_vae_recon(regressor, vae, image_y, device, args.batch_size,
                                                   use_mode=True, seed=args.vae_seed), gt)
        vae_sample = pooled_rmse(regress_vae_recon(regressor, vae, image_y, device, args.batch_size,
                                                   use_mode=False, seed=args.vae_seed), gt)
        notes["vae"] = "latent_dist.mode(); with .sample(), seed %d: %.2f" % (args.vae_seed, vae_sample)

    # ---- rows 4-5: frozen U-Net on generated frames ---------------------------- #
    regen = find_regen_npz(args.regen_npz)
    if regen is None:
        notes["gen_one"] = notes["gen_mean"] = (
            "no regenerated run yet: python eval/reproduce_comparison.py --mode regenerate --rows propFuture")
    else:
        d = np.load(regen, allow_pickle=True)
        if d["ens_ghi"].shape[0] != len(gt) or not np.allclose(d["GT"], gt, atol=1e-3):
            raise SystemExit("%s does not cover the same 1998 windows in the same order." % regen)
        got["gen_one"], got["gen_mean"] = member_scores(d["ens_ghi"], gt)
        notes["gen_mean"] = "from %s" % regen
        same_head = np.array_equal(d["S"], stored["S"])
        notes["gen_one"] = ("regenerated head forecasts %s the stored ones"
                            % ("are bit-identical to" if same_head else "DIFFER from"))

    # ---- report ---------------------------------------------------------------- #
    print("\nTable 3 (preprint): RMSE [W/m^2] on the 1998-window matched test subset\n")
    print("%-52s %-16s %8s %8s  %s" % ("Frames read", "Read by", "paper", "ours", "result"))
    print("-" * 100)
    n_pass = n_run = 0
    for key, frames, reader, paper in ROWS:
        if key in got:
            n_run += 1
            ok = abs(round(got[key], 1) - paper) <= TOL + 1e-9
            n_pass += ok
            print("%-52s %-16s %8.1f %8.2f  %s" % (frames, reader, paper, got[key], "PASS" if ok else "DIFF"))
        else:
            print("%-52s %-16s %8.1f %8s  %s" % (frames, reader, paper, "--", "NOT RUN"))
        if key in notes:
            print("%54s(%s)" % ("", notes[key]))
    print("-" * 100)
    print("%d/%d computed rows match the paper at its printed precision; %d/%d rows computed."
          % (n_pass, n_run, n_run, len(ROWS)))


if __name__ == "__main__":
    main()
