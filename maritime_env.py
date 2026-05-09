"""
Maritime Evader Environment
============================
A Gymnasium environment where an RL agent (evader) must navigate from start
to goal while avoiding an intelligent interceptor. The evader can hide in
high-traffic civilian shipping lanes (derived from real AIS data) to reduce
detection probability.

The interceptor is a built-in heuristic agent that:
  - Patrols randomly when it hasn't detected the evader
  - Pursues aggressively when the evader is detected
  - Detection range shrinks in high-traffic areas (the evader can "hide")
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

GRID_SIZE = 100


class MaritimeEvaderEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None, traffic_density_path="traffic_density.npy"):
        super().__init__()
        self.render_mode = render_mode

        # Load real AIS traffic density map
        try:
            self.density_map = np.load(traffic_density_path)
        except FileNotFoundError:
            print("Warning: density map not found, using random fallback.")
            self.density_map = np.random.rand(GRID_SIZE, GRID_SIZE) * 0.3

        # Observation: [evader_x, evader_y, evader_vx, evader_vy,
        #               goal_x, goal_y, local_density,
        #               interceptor_x, interceptor_y, detected_flag]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        # Action: [thrust (-1 to 1), steering (-1 to 1)]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.max_steps = 500
        self.screen = None
        self.screen_size = 600
        self.clock = None

    # ------------------------------------------------------------------
    # Core Gym API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        self.evader_pos = np.array([0.1, 0.1])
        self.evader_vel = np.array([0.0, 0.0])
        self.interceptor_pos = np.array([0.5, 0.5])
        self.interceptor_vel = np.array([0.0, 0.0])
        self.goal = np.array([0.9, 0.9])
        self.detected = False

        self._patrol_target = self._random_patrol_point()
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1

        # 1. Move evader
        thrust = np.clip(action[0], -1.0, 1.0)
        steering = np.clip(action[1], -1.0, 1.0)
        speed = 0.02 * (thrust + 1.0) / 2.0          # [0, 0.02]
        angle = steering * np.pi                       # [-π, π]
        self.evader_vel = np.array([speed * np.cos(angle), speed * np.sin(angle)])
        self.evader_pos = np.clip(self.evader_pos + self.evader_vel, 0.0, 1.0)

        # 2. Sensor model
        self._update_detection()

        # 3. Move interceptor (heuristic)
        self._move_interceptor()

        # 4. Reward
        dist_to_goal = np.linalg.norm(self.evader_pos - self.goal)
        dist_to_interceptor = np.linalg.norm(self.evader_pos - self.interceptor_pos)
        density = self._get_density(self.evader_pos)

        reward = -0.03                       # step penalty (encourages speed)
        reward -= dist_to_goal * 0.3         # strong pull toward goal
        reward += density * 0.1              # stay in traffic (stealth)
        if self.detected:
            reward -= 0.3                    # penalty for being seen

        terminated = False

        if dist_to_interceptor < 0.05:       # caught
            reward = -50.0
            terminated = True
        elif dist_to_goal < 0.05:            # reached goal
            reward = 50.0
            terminated = True

        truncated = self.steps >= self.max_steps

        info = {
            "detected": self.detected,
            "dist_to_goal": dist_to_goal,
            "dist_to_interceptor": dist_to_interceptor,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_obs(self):
        density = self._get_density(self.evader_pos)
        return np.array([
            self.evader_pos[0], self.evader_pos[1],
            self.evader_vel[0], self.evader_vel[1],
            self.goal[0], self.goal[1],
            density,
            self.interceptor_pos[0], self.interceptor_pos[1],
            float(self.detected),
        ], dtype=np.float32)

    def _get_density(self, pos):
        gx = int(np.clip(pos[0], 0, 0.999) * GRID_SIZE)
        gy = int(np.clip(pos[1], 0, 0.999) * GRID_SIZE)
        return float(self.density_map[gy, gx])

    def _random_patrol_point(self):
        return self.np_random.uniform(0.1, 0.9, size=2)

    def _move_interceptor(self):
        """Heuristic interceptor: chase if detected, else patrol."""
        if self.detected:
            target = self.evader_pos + self.np_random.normal(0, 0.02, size=2)
            speed = 0.025
        else:
            target = self._patrol_target
            speed = 0.015
            if np.linalg.norm(self.interceptor_pos - self._patrol_target) < 0.05:
                self._patrol_target = self._random_patrol_point()

        direction = target - self.interceptor_pos
        dist = np.linalg.norm(direction)
        if dist > 0:
            direction = direction / dist
        self.interceptor_vel = direction * speed
        self.interceptor_pos = np.clip(self.interceptor_pos + self.interceptor_vel, 0.0, 1.0)

    def _update_detection(self):
        """Detection range shrinks in high-traffic areas."""
        dist = np.linalg.norm(self.interceptor_pos - self.evader_pos)
        density = self._get_density(self.evader_pos)
        speed = np.linalg.norm(self.evader_vel)

        base_radius = 0.2
        density_penalty = density * 0.1
        speed_bonus = (speed / 0.02) * 0.05
        detection_radius = max(0.01, base_radius - density_penalty + speed_bonus)
        self.detected = dist < detection_radius

    # ------------------------------------------------------------------
    # Rendering (optional, requires pygame)
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode is None:
            return None

        try:
            import pygame
        except ImportError:
            return None

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((self.screen_size, self.screen_size))
                pygame.display.set_caption("Maritime Evader-Interceptor")
            else:
                self.screen = pygame.Surface((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        surf = pygame.Surface((GRID_SIZE, GRID_SIZE))
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                v = int(min(255, self.density_map[y, x] * 255))
                color = (0, 0, 255 - int(v * 0.5)) if v == 0 else (v, 255 - v, 255 - v)
                surf.set_at((x, y), color)
        surf = pygame.transform.scale(surf, (self.screen_size, self.screen_size))
        self.screen.blit(surf, (0, 0))

        def to_px(pos):
            return int(pos[0] * self.screen_size), int((1 - pos[1]) * self.screen_size)

        pygame.draw.circle(self.screen, (0, 255, 0), to_px(self.goal), 15)
        color = (255, 0, 0) if self.detected else (255, 150, 150)
        pygame.draw.circle(self.screen, color, to_px(self.evader_pos), 8)
        pygame.draw.circle(self.screen, (255, 255, 0), to_px(self.interceptor_pos), 10, 2)

        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        elif self.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), (1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.quit()
            self.screen = None
