# GAN Pipeline for Tangle

A reproducible DCGAN (Deep Convolutional GAN) pipeline built for [TangleML](https://tangleml.com).

## Prerequisites

- **Docker** is required to run this pipeline locally
- For cloud deployment options, see the [Tangle documentation](https://tangleml.com/docs)

## Quick Start

1. **Build the Docker image**:
   ```bash
   docker build -t tangle-fashgan:dev -f Dockerfile .
   ```

2. **Install and run Tangle locally** following the [installation guide](https://tangleml.com/docs/install)

3. **Add components to your pipeline** using one of these methods:
   - **Drag and drop** the YAML files from `components/` into the Tangle Studio
   - **Import via URL** or file upload in the component library
   - Use the standard library if these components are published

   The three component files are:
   - `components/prepare_tfds_images/component.yaml` - Dataset preparation
   - `components/train_dcgan/component.yaml` - GAN training
   - `components/report_dcgan/component.yaml` - Report generation

4. **Build your pipeline** by connecting the components in the visual editor

5. **Run and monitor** your pipeline execution

## Viewing Generated Reports (Optional)

The `report_dcgan` component generates an HTML report with loss curves and sample images. 

To view the report in your browser, configure Tangle's artifact serving by adding this to `start_local.py`:

```python
ARTIFACTS_FS_ROOT = artifacts_dir_path.resolve()  # only serve stuff under data/artifacts

def _is_under_root(p: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        p.resolve().relative_to(root)
        return True
    except Exception:
        return False

@app.get("/Users/{abs_path:path}")
def serve_users_files(abs_path: str, request: Request):
    fs_path = (pathlib.Path("/Users") / abs_path).resolve()
    
    if not _is_under_root(fs_path, ARTIFACTS_FS_ROOT):
        raise HTTPException(status_code=404, detail="Not Found")
    
    if fs_path.is_dir():
        if not request.url.path.endswith("/"):
            return RedirectResponse(url=request.url.path + "/", status_code=307)
        
        index = fs_path / "index.html"
        if index.exists():
            return FileResponse(str(index), media_type="text/html; charset=utf-8")
        
        items = sorted(fs_path.iterdir(), key=lambda x: (x.is_file(), x.name))
        base = request.url.path.rstrip("/")
        links = []
        for item in items:
            name = item.name + ("/" if item.is_dir() else "")
            href = f"{base}/{item.name}"
            links.append(f'<li><a href="{html.escape(href)}">{html.escape(name)}</a></li>')
        return HTMLResponse("<h3>Directory</h3><ul>" + "\n".join(links) + "</ul>")
    
    if not fs_path.is_file():
        raise HTTPException(status_code=404, detail="Not Found")
    
    return FileResponse(str(fs_path))
```

This allows you to view the generated `index.html` report directly in your browser via the served artifact path.

## Learn More

Read the full walkthrough: [Reproducible GAN Pipelines with Tangle](https://www.montek.dev/post/reproducible-gan-pipelines-with-tangle)

## Project Structure

```
gan-tangle/
  app/                  # Python scripts for each pipeline step
  components/           # TangleML component definitions (YAML)
  Dockerfile           # Container image definition
```

