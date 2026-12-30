# Architecture

Flask serves a dashboard and JSON API. Ollama is isolated in `iala.llm.ollama`; it is never prompted to calculate probabilities. Validated topics flow into `RoadmapOptimizer`, which calls `ProbabilityService`. SQLite retains the immutable original roadmap and the evolving optimized roadmap/mastery history.
