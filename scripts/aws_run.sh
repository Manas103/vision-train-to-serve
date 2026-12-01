#!/usr/bin/env bash
# Deploys the service to AWS Lambda (deploy/aws/main.tf: ECR, S3 model, IAM-auth function
# URL), runs scripts/remote_check.py against it from this machine, copies the results to
# results/aws/, then destroys everything and checks that nothing is left. The destroy runs
# on any exit.
#
#   AWS=aws scripts/aws_run.sh        (AWS: the aws CLI to use; credentials from `aws login`)
#
# Needs: terraform, docker (buildx if present), python3, artifacts/model.onnx (scripts/fetch_model.sh
# or scripts/export_models.py), and the Imagenette JPEGs at $RAW for the remote check.
set -euo pipefail
cd "$(dirname "$0")/.."
AWS=${AWS:-aws}
REGION=${REGION:-us-east-1}
RUN=${RUN_ID:-r$(date +%m%d%H%M)}
RAW=${RAW:-$HOME/vtts_data/imagenette2-320}
OUT=results/aws
TF="terraform -chdir=deploy/aws"
VARS=(-var run_id="$RUN" -var region="$REGION" -var model_path="$(pwd)/artifacts/model.onnx")
mkdir -p "$OUT"
[ -f artifacts/model.onnx ] || { echo "artifacts/model.onnx missing (scripts/fetch_model.sh)"; exit 1; }

creds() { eval "$("$AWS" configure export-credentials --format env | tr -d '\r')"; export AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION; }
aws_() { "$AWS" --region "$REGION" "$@" | tr -d '\r'; }

destroy() {
  set +e
  creds
  $TF destroy -auto-approve -input=false "${VARS[@]}" -var create_function=true | tail -2
  # check real state by name, not the tagging API (it lists deleted resources for a while)
  {
    echo "run $RUN, checked after terraform destroy:"
    echo "Lambda functions: $(aws_ lambda list-functions --query "length(Functions[?FunctionName=='vtts-$RUN'])" --output text)"
    echo "ECR repositories: $(aws_ ecr describe-repositories --query "length(repositories[?repositoryName=='vision-train-to-serve'])" --output text)"
    echo "S3 buckets: $(aws_ s3api list-buckets --query "length(Buckets[?starts_with(Name, 'vtts-$RUN-')])" --output text)"
    echo "IAM roles: $(aws_ iam list-roles --query "length(Roles[?RoleName=='vtts-$RUN-function'])" --output text)"
    echo "log groups: $(aws_ logs describe-log-groups --log-group-name-prefix "/aws/lambda/vtts-$RUN" --query 'length(logGroups)' --output text)"
  } | tee "$OUT/left_after_destroy.txt"
}
trap destroy EXIT

creds
$TF init -input=false >/dev/null
echo "== ECR repository, S3 bucket with the model, IAM role"
$TF apply -auto-approve -input=false "${VARS[@]}" -var create_function=false | tail -1
REPO=$($TF output -raw ecr_repository_url)

echo "== image (Dockerfile target lambda, linux/amd64, no provenance index: Lambda rejects OCI indexes)"
export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d) # the default config may name a credential helper that cannot run here
[ -d "$HOME/.docker/cli-plugins" ] && ln -s "$HOME/.docker/cli-plugins" "$DOCKER_CONFIG/cli-plugins"
aws_ ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}" >/dev/null
if docker buildx version >/dev/null 2>&1; then
  docker buildx build -q --provenance=false --platform linux/amd64 --target lambda -t "$REPO:lambda" --load . >/dev/null
else  # the classic builder writes a Docker v2 manifest, which Lambda accepts (this machine is amd64)
  docker build -q --target lambda -t "$REPO:lambda" . >/dev/null
fi
docker push -q "$REPO:lambda" >/dev/null
docker image inspect "$REPO:lambda" --format '{{.Size}}' | awk '{printf "image size: %.0f MB\n", $1/1e6}' | tee "$OUT/image.txt"

echo "== function"
creds
$TF apply -auto-approve -input=false "${VARS[@]}" -var create_function=true | tail -1
URL=$($TF output -raw function_url)
FN=$($TF output -raw function_name)
aws_ lambda wait function-active-v2 --function-name "$FN"

echo "== checks"
tmp=$(mktemp -d)
python3 -m venv "$tmp/venv" && "$tmp/venv/bin/pip" -q install botocore numpy pillow
"$tmp/venv/bin/python" scripts/remote_check.py "$URL" --raw "$RAW" --sigv4 "$REGION" --n 200 | tee "$OUT/remote_check.txt"
sleep 10
aws_ logs filter-log-events --log-group-name "/aws/lambda/$FN" --filter-pattern REPORT \
  --query 'events[].message' --output text | tr '\t' '\n' | grep REPORT > "$OUT/lambda_reports.txt" || true
{
  echo "invocations reported: $(wc -l < "$OUT/lambda_reports.txt")"
  echo "cold starts (Init Duration present): $(grep -c 'Init Duration' "$OUT/lambda_reports.txt" || true)"
  grep -o 'Init Duration: [0-9.]* ms' "$OUT/lambda_reports.txt" | head -3
  grep -o 'Max Memory Used: [0-9]* MB' "$OUT/lambda_reports.txt" | sort -t: -k2 -n | tail -1
  aws_ lambda get-function-configuration --function-name "$FN" \
    --query '{memory:MemorySize,timeout:Timeout,arch:Architectures[0],package:PackageType}' --output json
} | tee "$OUT/deployment.txt"
rm -rf "$tmp"
