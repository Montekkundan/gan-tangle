import argparse, csv, json, os, random
from pathlib import Path

import numpy as np
import tensorflow as tf


def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_generator(latent_dim: int, img_size: int, channels: int) -> tf.keras.Model:
    # Assumes img_size is 28 or 32-ish. For 28, we generate 28 via 7->14->28.
    init = img_size // 4  # 7 if 28
    inputs = tf.keras.Input(shape=(latent_dim,), name="z")
    x = tf.keras.layers.Dense(init * init * 256, use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Reshape((init, init, 256))(x)

    x = tf.keras.layers.Conv2DTranspose(128, 5, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)

    x = tf.keras.layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)

    x = tf.keras.layers.Conv2D(channels, 5, padding="same", activation="sigmoid")(x)

    # If img_size not exactly init*4, resize to target to be safe.
    if (init * 4) != img_size:
        x = tf.keras.layers.Resizing(img_size, img_size)(x)

    return tf.keras.Model(inputs, x, name="generator")


def build_discriminator(img_size: int, channels: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(img_size, img_size, channels), name="image")
    x = tf.keras.layers.Conv2D(64, 5, strides=2, padding="same")(inputs)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Conv2D(128, 5, strides=2, padding="same")(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, x, name="discriminator")


class DCGAN(tf.keras.Model):
    def __init__(self, generator, discriminator, latent_dim):
        super().__init__()
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)

    def compile(self, g_opt, d_opt, **kwargs):
        super().compile(**kwargs)
        self.g_opt = g_opt
        self.d_opt = d_opt
        self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")
        self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")

    @property
    def metrics(self):
        return [self.g_loss_metric, self.d_loss_metric]

    def train_step(self, real_images):
        batch_size = tf.shape(real_images)[0]

        # Train discriminator
        z = tf.random.normal((batch_size, self.latent_dim))
        fake_images = self.generator(z, training=True)

        with tf.GradientTape() as tape:
            real_preds = self.discriminator(real_images, training=True)
            fake_preds = self.discriminator(fake_images, training=True)

            d_loss_real = self.loss_fn(tf.ones_like(real_preds), real_preds)
            d_loss_fake = self.loss_fn(tf.zeros_like(fake_preds), fake_preds)
            d_loss = d_loss_real + d_loss_fake

        grads = tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_opt.apply_gradients(zip(grads, self.discriminator.trainable_variables))

        # Train generator
        z = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as tape:
            gen_images = self.generator(z, training=True)
            gen_preds = self.discriminator(gen_images, training=True)
            g_loss = self.loss_fn(tf.ones_like(gen_preds), gen_preds)

        grads = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_opt.apply_gradients(zip(grads, self.generator.trainable_variables))

        self.g_loss_metric.update_state(g_loss)
        self.d_loss_metric.update_state(d_loss)
        return {"g_loss": self.g_loss_metric.result(), "d_loss": self.d_loss_metric.result()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_npz", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--beta_1", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle_buffer", type=int, default=60000)

    p.add_argument("--out_generator", required=True)
    p.add_argument("--out_discriminator", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--out_summary", required=True)
    args = p.parse_args()

    set_all_seeds(args.seed)

    # Ensure parents exist for file outputs
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_generator).mkdir(parents=True, exist_ok=True)
    Path(args.out_discriminator).mkdir(parents=True, exist_ok=True)

    data = np.load(args.dataset_npz)
    images = data["images"].astype(np.float32)

    if images.ndim != 4:
        raise ValueError(f"Expected images to be [N,H,W,C], got shape={images.shape}")

    img_size = int(images.shape[1])
    channels = int(images.shape[3])

    ds = tf.data.Dataset.from_tensor_slices(images)
    n = int(images.shape[0])
    buf = min(args.shuffle_buffer, n) if n > 0 else 1
    ds = ds.shuffle(buf, seed=args.seed, reshuffle_each_iteration=True)
    ds = ds.batch(args.batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    gen = build_generator(args.latent_dim, img_size, channels)
    disc = build_discriminator(img_size, channels)

    gan = DCGAN(gen, disc, args.latent_dim)
    g_opt = tf.keras.optimizers.Adam(learning_rate=args.learning_rate, beta_1=args.beta_1)
    d_opt = tf.keras.optimizers.Adam(learning_rate=args.learning_rate, beta_1=args.beta_1)
    gan.compile(g_opt=g_opt, d_opt=d_opt)

    history = gan.fit(ds, epochs=args.epochs, verbose=1)

    # Save log CSV
    g_losses = history.history.get("g_loss", [])
    d_losses = history.history.get("d_loss", [])
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "g_loss", "d_loss"])
        for i in range(len(g_losses)):
            w.writerow([i + 1, float(g_losses[i]), float(d_losses[i]) if i < len(d_losses) else ""])

    summary = {
        "dataset_npz": args.dataset_npz,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "latent_dim": args.latent_dim,
        "learning_rate": args.learning_rate,
        "beta_1": args.beta_1,
        "seed": args.seed,
        "image_size": img_size,
        "channels": channels,
        "final_g_loss": float(g_losses[-1]) if g_losses else None,
        "final_d_loss": float(d_losses[-1]) if d_losses else None,
    }
    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    # Export models as SavedModel directories (good for artifact directories)
    gen.export(args.out_generator)
    disc.export(args.out_discriminator)


if __name__ == "__main__":
    main()
