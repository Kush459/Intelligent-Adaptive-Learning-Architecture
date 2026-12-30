-- IALA (Intelligent Adaptive Learning Architecture)
-- MySQL 9.5+ Database Schema
-- Charset: utf8mb4 / Collation: utf8mb4_unicode_ci / Engine: InnoDB
--
-- Usage:
--   mysql -u root -p < database/schema.sql
--
-- Tables (in foreign-key creation order):
--   1. users
--   2. learning_goals
--   3. roadmaps
--   4. topic_mastery
--   5. quiz_attempts
--   6. adaptations
--   7. todos
--   8. module_attempts

CREATE DATABASE IF NOT EXISTS `iala`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `iala`;

-- ---------------------------------------------------------------------
-- 1. users — registered learner accounts
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `users` (
  `id`            INT          NOT NULL AUTO_INCREMENT,
  `name`          VARCHAR(255) NOT NULL,
  `email`         VARCHAR(255) NOT NULL,
  `password_hash` VARCHAR(255) NOT NULL,
  `created_at`    VARCHAR(64)  NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `email` (`email`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 2. learning_goals — learner profile snapshots per roadmap
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `learning_goals` (
  `id`           INT         NOT NULL AUTO_INCREMENT,
  `profile_json` LONGTEXT    NOT NULL,
  `created_at`   VARCHAR(64) NOT NULL,
  `user_id`      INT         DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_learning_goals_user` (`user_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 3. roadmaps — original, optimized, and curriculum JSON per goal
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `roadmaps` (
  `id`                INT         NOT NULL AUTO_INCREMENT,
  `goal_id`           INT         NOT NULL,
  `source`            TEXT        NOT NULL,
  `original_json`     LONGTEXT    NOT NULL,
  `optimized_json`    LONGTEXT    NOT NULL,
  `created_at`        VARCHAR(64) NOT NULL,
  `curriculum_json`   LONGTEXT    DEFAULT NULL,
  `user_id`           INT         DEFAULT NULL,
  `parent_roadmap_id` INT         DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_roadmaps_user` (`user_id`),
  KEY `goal_id` (`goal_id`),
  CONSTRAINT `roadmaps_ibfk_1`
    FOREIGN KEY (`goal_id`) REFERENCES `learning_goals` (`id`)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 4. topic_mastery — latest Bayesian mastery estimate per roadmap topic
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `topic_mastery` (
  `roadmap_id` INT          NOT NULL,
  `topic_id`   VARCHAR(191) NOT NULL,
  `mastery`    DOUBLE       NOT NULL,
  `updated_at` VARCHAR(64)  NOT NULL,
  PRIMARY KEY (`roadmap_id`, `topic_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 5. quiz_attempts — topic-level quiz scores, binomial & Bayes audit log
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `quiz_attempts` (
  `id`            INT          NOT NULL AUTO_INCREMENT,
  `roadmap_id`    INT          NOT NULL,
  `topic_id`      VARCHAR(191) NOT NULL,
  `score`         INT          NOT NULL,
  `total`         INT          NOT NULL,
  `binomial_json` LONGTEXT     NOT NULL,
  `prior`         DOUBLE       NOT NULL,
  `posterior`     DOUBLE       NOT NULL,
  `created_at`    VARCHAR(64)  NOT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_quiz_attempts_roadmap` (`roadmap_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 6. adaptations — history of roadmap re-optimizations after quizzes
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `adaptations` (
  `id`           INT         NOT NULL AUTO_INCREMENT,
  `roadmap_id`   INT         NOT NULL,
  `reason`       TEXT        NOT NULL,
  `details_json` LONGTEXT    NOT NULL,
  `created_at`   VARCHAR(64) NOT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_adaptations_roadmap` (`roadmap_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 7. todos — module tasks (week_number > 0) & custom tasks (week_number = -1)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `todos` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `roadmap_id`  INT          NOT NULL,
  `user_id`     INT          DEFAULT NULL,
  `week_number` INT          NOT NULL,
  `title`       VARCHAR(500) NOT NULL,
  `due_date`    VARCHAR(32)  DEFAULT NULL,
  `status`      VARCHAR(32)  NOT NULL DEFAULT 'pending',
  `created_at`  VARCHAR(64)  NOT NULL,
  `updated_at`  VARCHAR(64)  NOT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_todos_roadmap` (`roadmap_id`),
  KEY `idx_todos_user` (`user_id`),
  CONSTRAINT `todos_ibfk_1`
    FOREIGN KEY (`roadmap_id`) REFERENCES `roadmaps` (`id`)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------
-- 8. module_attempts — 2-week module quiz attempts and pass/fail state
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `module_attempts` (
  `id`           INT         NOT NULL AUTO_INCREMENT,
  `roadmap_id`   INT         NOT NULL,
  `user_id`      INT         DEFAULT NULL,
  `module_index` INT         NOT NULL,
  `score`        INT         NOT NULL,
  `total`        INT         NOT NULL,
  `success_rate` DOUBLE      NOT NULL,
  `passed`       TINYINT(1)  NOT NULL,
  `created_at`   VARCHAR(64) NOT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_module_attempts_roadmap` (`roadmap_id`, `module_index`),
  CONSTRAINT `module_attempts_ibfk_1`
    FOREIGN KEY (`roadmap_id`) REFERENCES `roadmaps` (`id`)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
