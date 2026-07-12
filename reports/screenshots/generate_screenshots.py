import os
import subprocess
import html
from pathlib import Path

root = Path(r"C:\MTECH-REPO\SEM3\MLOps\Assignment\heart-disease-classifier")
out_dir = root / "reports" / "screenshots"
out_dir.mkdir(exist_ok=True)
chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def run(cmd: str) -> str:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=root)
    return (proc.stdout or "") + (proc.stderr or "")


def make_html(title: str, body: str) -> str:
    escaped = html.escape(body).replace("\n", "<br/>")
    return f"""<!doctype html>
<html>
<head><meta charset='utf-8'/><style>
body {{font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #111;}}
pre {{white-space: pre-wrap; word-wrap: break-word; background: #0f172a; color: #e2e8f0; padding: 16px; border-radius: 8px;}}
h1 {{margin-bottom: 8px;}}
</style></head>
<body>
<h1>{title}</h1>
<pre>{escaped}</pre>
</body>
</html>"""


def capture(target: str, png_path: Path) -> None:
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=1600,1200",
        f"--screenshot={png_path}",
        target,
    ]
    subprocess.run(cmd, check=True, cwd=root)


# Collect evidence
manual = run(r".\.venv\Scripts\python.exe manual_verification.py")
docker_images = run(r'docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.Size}}" | findstr heart-disease-api')
pods = run(r'"C:\Users\manoj\AppData\Local\Programs\DockerDesktop\resources\bin\kubectl.exe" get pods -n heart-disease')
svc = run(r'"C:\Users\manoj\AppData\Local\Programs\DockerDesktop\resources\bin\kubectl.exe" get svc -n heart-disease')
api = run(r'"C:\Users\manoj\AppData\Local\Programs\DockerDesktop\resources\bin\curl.exe" -s http://localhost:8000/health && echo. && "C:\Users\manoj\AppData\Local\Programs\DockerDesktop\resources\bin\curl.exe" -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @api/sample_request.json')

# Write HTML evidence files
(out_dir / "screenshot2-manual-verification.html").write_text(make_html("Manual verification", manual), encoding="utf-8")
(out_dir / "screenshot3-docker-images.html").write_text(make_html("Docker images", docker_images), encoding="utf-8")
(out_dir / "screenshot4-kubectl-pods.html").write_text(make_html("kubectl get pods", pods), encoding="utf-8")
(out_dir / "screenshot5-kubectl-svc.html").write_text(make_html("kubectl get svc", svc), encoding="utf-8")
(out_dir / "screenshot6-api-curl.html").write_text(make_html("Live API responses", api), encoding="utf-8")

# Capture screenshots
capture("https://github.com/manojpvs18/heart-disease-classifier/actions", out_dir / "screenshot1-github-actions.png")
capture((out_dir / "screenshot2-manual-verification.html").resolve().as_uri(), out_dir / "screenshot2-manual-verification.png")
capture((out_dir / "screenshot3-docker-images.html").resolve().as_uri(), out_dir / "screenshot3-docker-images.png")
capture((out_dir / "screenshot4-kubectl-pods.html").resolve().as_uri(), out_dir / "screenshot4-kubectl-pods.png")
capture((out_dir / "screenshot5-kubectl-svc.html").resolve().as_uri(), out_dir / "screenshot5-kubectl-svc.png")
capture((out_dir / "screenshot6-api-curl.html").resolve().as_uri(), out_dir / "screenshot6-api-curl.png")
capture("http://localhost:8000/docs", out_dir / "screenshot7-swagger.png")
capture("http://localhost:3000", out_dir / "screenshot8-grafana.png")

print("Created screenshots:")
for p in sorted(out_dir.glob("screenshot*.png")):
    print(p.name)
