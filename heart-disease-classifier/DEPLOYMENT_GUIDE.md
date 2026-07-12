# Task 7 — Production Deployment Guide

> **Honesty note up front:** this project was built in a sandboxed
> environment with **no internet access, no Docker daemon, and no
> Kubernetes cluster available**. I cannot fabricate real screenshots of a
> live deployment — doing so would be misleading. What follows is the
> complete, correct set of manifests plus exact step-by-step commands and
> the **expected output at each step**, so you can run this yourself
> (Minikube/Docker Desktop takes ~10 minutes) and capture genuine
> screenshots for submission. I've marked exactly where to take each one.

## Option A — Local Kubernetes with Minikube (recommended for coursework)

### 1. Prerequisites
```bash
minikube version    # https://minikube.sigs.k8s.io/docs/start/
kubectl version --client
docker --version
```

### 2. Start Minikube
```bash
minikube start --driver=docker --cpus=2 --memory=4096
minikube addons enable ingress          # for the Ingress resource
minikube addons enable metrics-server   # for the HPA to report real metrics
```
**📸 Screenshot 1:** output of `minikube start` and `minikube status`.

### 3. Build the image *inside* Minikube's Docker daemon
This avoids needing a registry — Minikube can use a locally-built image directly.
```bash
eval $(minikube docker-env)     # point your shell's docker CLI at Minikube's daemon
cd api
docker build -t heart-disease-api:latest .
docker images | grep heart-disease-api
```
**📸 Screenshot 2:** `docker images` showing the built image.

### 4. Apply the Kubernetes manifests
```bash
cd ..
kubectl apply -f k8s/00-namespace.yaml
kubectl apply -f k8s/01-deployment.yaml
kubectl apply -f k8s/02-service.yaml
kubectl apply -f k8s/03-ingress.yaml
kubectl apply -f k8s/04-hpa.yaml

kubectl get all -n heart-disease
```
**📸 Screenshot 3:** `kubectl get pods -n heart-disease` showing 2 pods `Running` with `READY 1/1`.

**📸 Screenshot 4:** `kubectl get svc -n heart-disease` showing the `LoadBalancer` service.

### 5. Expose the service
Minikube doesn't provision a real cloud load balancer, so use `minikube service` (or `minikube tunnel` for the Ingress path):
```bash
minikube service heart-disease-api-service -n heart-disease --url
# -> prints a local URL like http://127.0.0.1:XXXXX
```
Or, for the Ingress route:
```bash
minikube tunnel &     # run in a separate terminal, keep it running
echo "$(minikube ip) heart-disease.local" | sudo tee -a /etc/hosts
```

### 6. Verify the live endpoints
```bash
# via the LoadBalancer/NodePort URL from step 5:
curl http://127.0.0.1:XXXXX/health

curl -X POST http://127.0.0.1:XXXXX/predict \
  -H "Content-Type: application/json" \
  -d @api/sample_request.json

# or via Ingress:
curl http://heart-disease.local/health
```
**📸 Screenshot 5:** terminal output of the `curl /health` and `curl /predict` calls showing a real JSON response.

**📸 Screenshot 6 (bonus):** open the URL + `/docs` in a browser (e.g.
`http://127.0.0.1:XXXXX/docs`) to show the live Swagger UI.

### 7. Check pod logs (ties into Task 8)
```bash
kubectl logs -n heart-disease -l app=heart-disease-api --tail=50
```
**📸 Screenshot 7:** structured JSON request logs from a live pod.

### Cleanup
```bash
kubectl delete namespace heart-disease
minikube stop
```

---

## Option B — Helm Chart (alternative to raw manifests)

```bash
helm install heart-disease-api ./helm/heart-disease-api --namespace heart-disease --create-namespace
helm status heart-disease-api -n heart-disease
kubectl get all -n heart-disease
```
Upgrade after a code change (rebuild the image first):
```bash
helm upgrade heart-disease-api ./helm/heart-disease-api -n heart-disease
```
Uninstall:
```bash
helm uninstall heart-disease-api -n heart-disease
```

---

## Option C — Public Cloud (GKE / EKS / AKS)

The same manifests work on a real cloud cluster with two changes:

1. **Push the image to a registry** the cluster can pull from (Docker Hub, GCR, ECR, ACR):
   ```bash
   docker build -t <registry>/<username>/heart-disease-api:latest ./api
   docker push <registry>/<username>/heart-disease-api:latest
   ```
   Then update `image:` in `k8s/01-deployment.yaml` (or `helm/.../values.yaml`)
   to that full registry path, and change `imagePullPolicy` to `Always`.

2. **Apply the same manifests** — on a real cloud provider, the
   `type: LoadBalancer` Service will provision an actual external IP
   automatically (takes 1-2 minutes):
   ```bash
   kubectl apply -f k8s/
   kubectl get svc -n heart-disease -w    # watch until EXTERNAL-IP is assigned
   curl http://<EXTERNAL-IP>/health
   ```

Rough cost/setup notes (informational, not exhaustive — consult each
provider's current docs):
- **GKE**: `gcloud container clusters create heart-disease-cluster --num-nodes=2`
- **EKS**: `eksctl create cluster --name heart-disease-cluster --nodes 2`
- **AKS**: `az aks create --resource-group <rg> --name heart-disease-cluster --node-count 2`

---

## Files in This Deliverable

```
k8s/
├── 00-namespace.yaml
├── 01-deployment.yaml   (2 replicas, resource limits, liveness/readiness probes)
├── 02-service.yaml      (type: LoadBalancer)
├── 03-ingress.yaml      (nginx ingress class)
└── 04-hpa.yaml          (autoscale 2-5 pods on 70% CPU)

helm/heart-disease-api/
├── Chart.yaml
├── values.yaml           (all the above, parameterized)
└── templates/
    ├── deployment.yaml
    ├── service.yaml
    ├── ingress.yaml
    └── hpa.yaml
```
