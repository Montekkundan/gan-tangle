import argparse, csv, os, random, zipfile, tempfile, shutil
from pathlib import Path

import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _load_generator_export(export_dir: str):
    obj = tf.saved_model.load(export_dir)

    if hasattr(obj, "serve"):
        return lambda z: obj.serve(z)

    if hasattr(obj, "signatures") and obj.signatures:
        sig = obj.signatures.get("serving_default") or next(iter(obj.signatures.values()))

        def _call(z):
            out = sig(z)
            if isinstance(out, dict):
                return next(iter(out.values()))
            return out

        return _call

    raise RuntimeError(f"Could not find callable endpoint in SavedModel at: {export_dir}")


def make_grid(images: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n = min(images.shape[0], rows * cols)
    h, w, c = images.shape[1], images.shape[2], images.shape[3]
    grid = np.zeros((rows * h, cols * w, c), dtype=images.dtype)
    for idx in range(n):
        r = idx // cols
        cl = idx % cols
        grid[r * h : (r + 1) * h, cl * w : (cl + 1) * w, :] = images[idx]
    return grid


def _write_index_html(report_dir: Path):
    # Basic HTML for report
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>DCGAN Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; }}
    .row {{ display: grid; grid-template-columns: 1fr; gap: 24px; max-width: 900px; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; }}
    pre {{ background: #f7f7f7; padding: 12px; border-radius: 8px; overflow-x: auto; }}
    a {{ color: #0b57d0; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <h1>DCGAN Run Report</h1>

  <div class="row">
    <section>
      <h2>Loss curve</h2>
      <img src="loss_plot.png" alt="Loss plot"/>
    </section>

    <section>
      <h2>Sample grid</h2>
      <img src="grid.png" alt="Generated samples grid"/>
    </section>

    <section>
      <h2>Run summary</h2>
      <pre id="summary">(loading...)</pre>
      <p>
        Downloads:
        <a href="samples.zip">samples.zip</a> |
        <a href="samples.npy">samples.npy</a> |
        <a href="run_summary.txt">run_summary.txt</a>
      </p>
    </section>
  </div>

  <script>
    fetch("run_summary.txt").then(r => r.text()).then(t => {{
      document.getElementById("summary").textContent = t;
    }}).catch(() => {{
      document.getElementById("summary").textContent = "Could not load run_summary.txt";
    }});
  </script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--training_log_csv", required=True)
    p.add_argument("--generator_model", required=True)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--num_samples", type=int, default=16)
    p.add_argument("--grid_rows", type=int, default=4)
    p.add_argument("--grid_cols", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out_loss_plot", required=True)
    p.add_argument("--out_samples_zip", required=True)
    p.add_argument("--out_run_summary", required=True)

    p.add_argument("--out_report_dir", default="")

    args = p.parse_args()

    set_all_seeds(args.seed)

    Path(args.out_loss_plot).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_samples_zip).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_run_summary).parent.mkdir(parents=True, exist_ok=True)

    report_dir = Path(args.out_report_dir) if args.out_report_dir else None
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)

    epochs, g_loss, d_loss = [], [], []
    with open(args.training_log_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            epochs.append(int(row["epoch"]))
            g_loss.append(float(row["g_loss"]))
            d_loss.append(float(row["d_loss"]))

    plt.figure()
    plt.plot(epochs, g_loss, label="g_loss")
    plt.plot(epochs, d_loss, label="d_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_loss_plot, format="png", dpi=200)
    plt.close()

    gen_call = _load_generator_export(args.generator_model)
    z = tf.random.normal((args.num_samples, args.latent_dim), seed=args.seed)
    samples = gen_call(z)
    samples_np = samples.numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        grid = make_grid(samples_np, args.grid_rows, args.grid_cols)
        grid_path = td / "grid.png"
        plt.figure(figsize=(4, 4))
        if grid.shape[-1] == 1:
            plt.imshow(np.squeeze(grid), cmap="gray", vmin=0.0, vmax=1.0)
        else:
            plt.imshow(grid, vmin=0.0, vmax=1.0)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(grid_path, format="png", dpi=200)
        plt.close()

        npy_path = td / "samples.npy"
        np.save(npy_path, samples_np)

        with zipfile.ZipFile(args.out_samples_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(grid_path, arcname="grid.png")
            zf.write(npy_path, arcname="samples.npy")

        with open(args.out_run_summary, "w", encoding="utf-8") as f:
            f.write(f"epochs: {len(epochs)}\n")
            f.write(f"final_g_loss: {g_loss[-1] if g_loss else None}\n")
            f.write(f"final_d_loss: {d_loss[-1] if d_loss else None}\n")
            f.write(f"num_samples: {args.num_samples}\n")
            f.write(f"latent_dim: {args.latent_dim}\n")
            f.write(f"seed: {args.seed}\n")

        if report_dir is not None:
            shutil.copyfile(args.out_loss_plot, report_dir / "loss_plot.png")
            shutil.copyfile(grid_path, report_dir / "grid.png")
            shutil.copyfile(npy_path, report_dir / "samples.npy")
            shutil.copyfile(args.out_samples_zip, report_dir / "samples.zip")
            shutil.copyfile(args.out_run_summary, report_dir / "run_summary.txt")
            _write_index_html(report_dir)


if __name__ == "__main__":
    main()
