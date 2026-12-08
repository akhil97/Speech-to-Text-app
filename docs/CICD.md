# CI/CD: GitHub Actions to Cloud Run

`.github/workflows/ci-cd.yml` does two things:

- **Every pull request:** installs the app and runs `pytest`.
- **Every push to `main`** (a merged PR): runs the tests, then redeploys the existing Cloud Run service `stt-app` in `asia-south1`.

Because the service name and region stay the same, **the public URL does not change**. Each deploy creates a new revision of the same service; env vars, secrets, the Cloud SQL link, CPU, memory and scaling carry over.

GitHub proves its identity to Google Cloud with Workload Identity Federation, so no service-account key is stored in GitHub. The commands below were not run by the author: run them once in Cloud Shell and adjust if one fails.

## One-time Google Cloud setup (Cloud Shell)

```bash
export PROJECT_ID=<your-project-id>
export REPO=akhil97/Speech-to-Text-app
gcloud config set project $PROJECT_ID
PN=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com

# 1. A service account that GitHub will act as
gcloud iam service-accounts create github-deployer --display-name="GitHub Actions deployer"
SA=github-deployer@$PROJECT_ID.iam.gserviceaccount.com

# 2. Let it deploy Cloud Run from source (these roles are broad; tighten them if you like)
for role in roles/run.admin roles/cloudbuild.builds.editor roles/storage.admin \
            roles/artifactregistry.writer roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$SA --role=$role
done
# ...and let it deploy a service that runs as the default compute service account
gcloud iam service-accounts add-iam-policy-binding $PN-compute@developer.gserviceaccount.com \
  --member=serviceAccount:$SA --role=roles/iam.serviceAccountUser

# 3. Trust GitHub Actions runs from this one repository only
gcloud iam workload-identity-pools create github --location=global --display-name="GitHub"
gcloud iam workload-identity-pools providers create-oidc github-provider \
  --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository=='$REPO'"
gcloud iam service-accounts add-iam-policy-binding $SA \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PN/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"

# 4. Print the two values GitHub needs
gcloud iam workload-identity-pools providers describe github-provider \
  --location=global --workload-identity-pool=github --format='value(name)'
echo $SA
```

## One-time GitHub setup

In the repository: Settings, Secrets and variables, Actions, **Variables** tab, add three repository variables:

| Name | Value |
|---|---|
| `GCP_PROJECT_ID` | your project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | the long `projects/.../providers/github-provider` value printed in step 4 |
| `GCP_DEPLOY_SA` | `github-deployer@<project-id>.iam.gserviceaccount.com` |

These are identifiers, not secrets, so ordinary variables are fine.

## Day to day

1. Work on a branch and open a pull request: the tests run automatically.
2. Merge when the checks are green: the deploy job runs and prints the live URL (same as before).
3. To roll back, run `gcloud run services update-traffic stt-app --region asia-south1 --to-revisions=<previous-revision>=100`. List revisions with `gcloud run revisions list --service stt-app --region asia-south1`.

Until the setup above is done, merging to `main` will make the deploy job fail (the tests still run). Nothing is deployed in that case.

## Optional safeguards

- In Settings, Branches, protect `main` and require the "test" check to pass before merging.
- In Settings, Environments, create a `production` environment with required reviewers, then add `environment: production` to the deploy job to approve each deploy by hand.
