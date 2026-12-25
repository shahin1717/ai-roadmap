# Resources: Docker, Deployment and CI/CD

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Docker documentation, [What is a container?](https://docs.docker.com/learn/content/what-is-a-container/) | "What a container is" to "Where images come from" | Containers, images, registries |
| Docker documentation, [How image layers and the build cache work](https://docs.docker.com/learn/content/how-image-layers-and-the-build-cache-work/) | All of it | A worked example of the cache |
| Docker documentation, [Building best practices](https://docs.docker.com/build/building/best-practices/) | "Exclude with .dockerignore", "Leverage build cache", "Pin base image versions" | Writing good Dockerfiles |
| Sebastián Ramírez and contributors, [FastAPI in containers](https://fastapi.tiangolo.com/deployment/docker/) | From "Build a Docker Image for FastAPI" | Packaging a FastAPI service |
| Docker documentation, [Compose quickstart](https://docs.docker.com/compose/gettingstarted/) | Steps 2, 3 and 5 | Several containers, health checks, volumes |
| GitHub documentation, [Understanding GitHub Actions](https://docs.github.com/en/actions/get-started/understand-github-actions) | All of it | Workflows, events, jobs, steps, runners |
| GitHub documentation, [Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) | Up to "Testing your code" | A Python test workflow |
| Martin Fowler, [Continuous Integration](https://martinfowler.com/articles/continuousIntegration.html) | "Practices of Continuous Integration" | Practices that make CI work |

## Look up

- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/): every instruction, with sections on `CMD`, `HEALTHCHECK` and `USER`.
- [Build context](https://docs.docker.com/build/concepts/context/#dockerignore-files), the `.dockerignore` rules, and [cache invalidation](https://docs.docker.com/build/cache/invalidation/).
- Docker on [volumes](https://docs.docker.com/engine/storage/volumes/), [port publishing](https://docs.docker.com/engine/network/port-publishing/), [startup order in Compose](https://docs.docker.com/compose/how-tos/startup-order/) and [logging drivers](https://docs.docker.com/engine/logging/configure/).
- The [official PostgreSQL image](https://hub.docker.com/_/postgres): its variables and where version 18 keeps its data.
- GitHub on [publishing Docker images](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images), the [Container registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry), [protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) and [secure use of Actions](https://docs.github.com/en/actions/reference/security/secure-use).
- Caddy's [HTTPS quick-start](https://caddyserver.com/docs/quick-starts/https) and [automatic HTTPS](https://caddyserver.com/docs/automatic-https).

## Try

- Install [Docker](https://docs.docker.com/get-docker/) and rebuild the lesson's image after small edits, watching which steps are marked `CACHED`.
- Check your own files with [hadolint](https://github.com/hadolint/hadolint) (Dockerfiles) and [actionlint](https://github.com/rhysd/actionlint) (workflows). Neither needs Docker.

## Going further

- Martin Fowler, [Blue Green Deployment](https://martinfowler.com/bliki/BlueGreenDeployment.html) and [Continuous Delivery](https://martinfowler.com/bliki/ContinuousDelivery.html).
- Danilo Sato, [Canary Release](https://martinfowler.com/bliki/CanaryRelease.html).
- Alec Warner and Štěpán Davidovič, with others, [Canarying Releases](https://sre.google/workbook/canarying-releases/), chapter 16 of Google's *The Site Reliability Workbook*: choosing metrics and judging a canary.
- Rob Ewaschuk, [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/), chapter 6 of *Site Reliability Engineering*: "The Four Golden Signals".
- Adam Wiggins, [The Twelve-Factor App: Config](https://12factor.net/config): why settings live in the environment.

## Where this topic is used later

- [MLOps](../../deep-learning/mlops/README.md): the same tools applied to models.
