#!/bin/sh
# Creates the DVC bucket and a user that can only reach that bucket.
# Safe to run again: every step leaves existing data in place.
set -eu

mcli alias set geoint http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
mcli mb --ignore-existing geoint/geoint-dvc
mcli admin policy create geoint dvc-readwrite /init/dvc-policy.json
mcli admin user add geoint "$DVC_ACCESS_KEY_ID" "$DVC_SECRET_ACCESS_KEY"

# Attaching a policy that is already attached is an error, so check first.
case "$(mcli admin user info geoint "$DVC_ACCESS_KEY_ID")" in
  *dvc-readwrite*) ;;
  *) mcli admin policy attach geoint dvc-readwrite --user "$DVC_ACCESS_KEY_ID" ;;
esac

echo "MinIO is ready: bucket geoint-dvc, user $DVC_ACCESS_KEY_ID"
