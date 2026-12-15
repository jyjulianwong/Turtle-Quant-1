# Docker repository for the turtle-quant-1 image.
# Adopted into Terraform via the import block.
resource "google_artifact_registry_repository" "docker" {
  project       = var.turtlequant1_gcloud_project_id
  location      = var.turtlequant1_gcloud_region
  repository_id = "${var.turtlequant1_gcloud_project_id}-gar-usea1-docker"
  format        = "DOCKER"

  cleanup_policy_dry_run = false

  # Keep only the newest version of each package; delete all older ones.
  cleanup_policies {
    id     = "keep-latest-1"
    action = "KEEP"
    most_recent_versions {
      keep_count = 1
    }
  }

  cleanup_policies {
    id     = "delete-older"
    action = "DELETE"
    condition {
      tag_state = "ANY"
    }
  }
}

import {
  to = google_artifact_registry_repository.docker
  id = "projects/${var.turtlequant1_gcloud_project_id}/locations/${var.turtlequant1_gcloud_region}/repositories/${var.turtlequant1_gcloud_project_id}-gar-usea1-docker"
}
