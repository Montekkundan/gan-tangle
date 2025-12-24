import argparse, json, os, random
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_channels(img: tf.Tensor, channels: int) -> tf.Tensor:
    # img: [H,W,C] or [H,W]
    if img.shape.rank == 2:
        img = img[..., tf.newaxis]
    if img.shape.rank == 3 and img.shape[-1] == 3 and channels == 1:
        img = tf.image.rgb_to_grayscale(img)
    if img.shape.rank == 3 and img.shape[-1] == 1 and channels == 3:
        img = tf.tile(img, [1, 1, 3])
    return img


def make_preview_grid(images: np.ndarray, rows: int = 4, cols: int = 4) -> np.ndarray:
    n = min(images.shape[0], rows * cols)
    h, w, c = images.shape[1], images.shape[2], images.shape[3]
    grid = np.zeros((rows * h, cols * w, c), dtype=images.dtype)
    for idx in range(n):
        r = idx // cols
        cl = idx % cols
        grid[r*h:(r+1)*h, cl*w:(cl+1)*w, :] = images[idx]
    return grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--image_key", default="image")
    p.add_argument("--label_key", default="label")
    p.add_argument("--image_size", type=int, default=28)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--max_examples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out_npz", required=True)
    p.add_argument("--out_meta", required=True)
    p.add_argument("--out_preview", required=True)
    args = p.parse_args()

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_preview).parent.mkdir(parents=True, exist_ok=True)

    raw = tfds.load(args.dataset_name, split=args.split, as_supervised=False)

    def _map(example):
        img = example[args.image_key]
        lbl = example[args.label_key] if args.label_key in example else tf.constant(-1, dtype=tf.int64)

        img = tf.cast(img, tf.float32) / 255.0
        img = _ensure_channels(img, args.channels)
        img = tf.image.resize(img, [args.image_size, args.image_size], antialias=True)
        img = tf.clip_by_value(img, 0.0, 1.0)
        img = tf.reshape(img, [args.image_size, args.image_size, args.channels])

        return img, tf.cast(lbl, tf.int64)

    ds = raw.map(_map, num_parallel_calls=tf.data.AUTOTUNE)

    if args.max_examples and args.max_examples > 0:
        ds = ds.take(args.max_examples)

    ds = ds.batch(1024).prefetch(tf.data.AUTOTUNE)

    imgs_list = []
    lbls_list = []
    for batch_imgs, batch_lbls in ds:
        imgs_list.append(batch_imgs.numpy())
        lbls_list.append(batch_lbls.numpy())

    if len(imgs_list) == 0:
        images = np.zeros((0, args.image_size, args.image_size, args.channels), dtype=np.float32)
        labels = np.zeros((0,), dtype=np.int64)
    else:
        images = np.concatenate(imgs_list, axis=0).astype(np.float32)
        labels = np.concatenate(lbls_list, axis=0).astype(np.int64)

    meta = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "image_key": args.image_key,
        "label_key": args.label_key,
        "image_size": args.image_size,
        "channels": args.channels,
        "num_examples": int(images.shape[0]),
        "dtype": str(images.dtype),
        "min": float(images.min()) if images.size else None,
        "max": float(images.max()) if images.size else None,
    }

    with open(args.out_npz, "wb") as f:
        np.savez_compressed(f, images=images, labels=labels)

    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)

    if images.size:
        preview_src = images
    else:
        preview_src = np.zeros((16, args.image_size, args.image_size, args.channels), dtype=np.float32)

    preview = make_preview_grid(preview_src)
    plt.figure(figsize=(4, 4))
    if args.channels == 1:
        plt.imshow(np.squeeze(preview), cmap="gray", vmin=0.0, vmax=1.0)
    else:
        plt.imshow(preview, vmin=0.0, vmax=1.0)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.out_preview, format="png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
