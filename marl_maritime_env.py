import numpy as np
import gymnasium as gym
from gymnasium import spaces

GRID_SIZE = 100

class MARLMaritimeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, learning_agent="evader", opponent_model=None, render_mode=None, num_civilians=20):
        super().__init__()
        self.render_mode = render_mode
        self.num_civilians = num_civilians
        self.learning_agent = learning_agent
        self.opponent_model = opponent_model

        # Evader Observation: 10 vars
        # Interceptor Observation: 8 vars
        if self.learning_agent == "evader":
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        elif self.learning_agent == "interceptor":
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        else:
            raise ValueError("learning_agent must be 'evader' or 'interceptor'")

        self.max_steps = 500
        self.screen = None
        self.screen_size = 600
        self.clock = None

    def set_opponent_model(self, model):
        self.opponent_model = model

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        self.evader_pos = np.array([0.1, 0.1])
        self.evader_vel = np.array([0.0, 0.0])
        self.interceptor_pos = np.array([0.5, 0.5])
        self.interceptor_vel = np.array([0.0, 0.0])
        self.goal = np.array([0.9, 0.9])
        
        self.detected = False
        self.last_known_evader_pos = np.array([-1.0, -1.0])
        self.time_since_detected = 1.0 # 1.0 means never detected

        # Initialize civilian ships
        self.civilians = []
        for _ in range(self.num_civilians):
            pos = self.np_random.uniform(0.0, 1.0, size=2)
            angle = self.np_random.uniform(-np.pi, np.pi)
            speed = self.np_random.uniform(0.005, 0.015)
            vel = np.array([speed * np.cos(angle), speed * np.sin(angle)])
            self.civilians.append({"pos": pos, "vel": vel})

        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1

        # 1. Determine actions for both agents
        evader_action = np.zeros(2)
        interceptor_action = np.zeros(2)

        if self.learning_agent == "evader":
            evader_action = action
            if self.opponent_model is not None:
                int_obs = self._get_interceptor_obs()
                interceptor_action, _ = self.opponent_model.predict(int_obs, deterministic=True)
            else:
                interceptor_action = self.np_random.uniform(-1, 1, size=2)
        else:
            interceptor_action = action
            if self.opponent_model is not None:
                ev_obs = self._get_evader_obs()
                evader_action, _ = self.opponent_model.predict(ev_obs, deterministic=True)
            else:
                evader_action = self.np_random.uniform(-1, 1, size=2)

        # 2. Move Evader
        e_thrust = np.clip(evader_action[0], -1.0, 1.0)
        e_steering = np.clip(evader_action[1], -1.0, 1.0)
        e_speed = 0.02 * (e_thrust + 1.0) / 2.0
        e_angle = e_steering * np.pi
        self.evader_vel = np.array([e_speed * np.cos(e_angle), e_speed * np.sin(e_angle)])
        self.evader_pos = np.clip(self.evader_pos + self.evader_vel, 0.0, 1.0)

        # 3. Move Interceptor
        i_thrust = np.clip(interceptor_action[0], -1.0, 1.0)
        i_steering = np.clip(interceptor_action[1], -1.0, 1.0)
        i_speed = 0.025 * (i_thrust + 1.0) / 2.0  # Slightly faster than evader
        i_angle = i_steering * np.pi
        self.interceptor_vel = np.array([i_speed * np.cos(i_angle), i_speed * np.sin(i_angle)])
        self.interceptor_pos = np.clip(self.interceptor_pos + self.interceptor_vel, 0.0, 1.0)

        # 4. Move civilians
        for civ in self.civilians:
            civ["pos"] += civ["vel"]
            for i in range(2):
                if civ["pos"][i] < 0.0:
                    civ["pos"][i] = 0.0
                    civ["vel"][i] *= -1
                elif civ["pos"][i] > 1.0:
                    civ["pos"][i] = 1.0
                    civ["vel"][i] *= -1

        # 5. Sensor Model Updates
        self._update_detection()
        
        if self.detected:
            self.last_known_evader_pos = self.evader_pos.copy()
            self.time_since_detected = 0.0
        else:
            self.time_since_detected = min(1.0, self.time_since_detected + (1.0 / self.max_steps))

        # 6. Rewards
        dist_to_goal = np.linalg.norm(self.evader_pos - self.goal)
        dist_to_interceptor = np.linalg.norm(self.evader_pos - self.interceptor_pos)
        density = self._get_density(self.evader_pos)

        terminated = False
        evader_caught = dist_to_interceptor < 0.05
        evader_escaped = dist_to_goal < 0.05

        if evader_caught:
            terminated = True
        elif evader_escaped:
            terminated = True

        truncated = self.steps >= self.max_steps

        # Evader Reward
        r_evader = -0.03
        r_evader -= dist_to_goal * 0.3
        r_evader += density * 0.1
        if self.detected:
            r_evader -= 0.3
        if evader_caught:
            r_evader = -50.0
        elif evader_escaped:
            r_evader = 50.0

        # Interceptor Reward
        r_interceptor = -0.01 # small step penalty
        if self.detected:
            r_interceptor += 0.5 # rewarded for keeping evader in sight
            dist_to_known = np.linalg.norm(self.interceptor_pos - self.last_known_evader_pos)
            r_interceptor -= dist_to_known * 0.3 # rewarded for closing distance
        if evader_caught:
            r_interceptor = 50.0
        elif evader_escaped:
            r_interceptor = -50.0

        reward = r_evader if self.learning_agent == "evader" else r_interceptor

        info = {
            "detected": self.detected,
            "dist_to_goal": dist_to_goal,
            "dist_to_interceptor": dist_to_interceptor,
            "evader_caught": evader_caught,
            "evader_escaped": evader_escaped
        }
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        if self.learning_agent == "evader":
            return self._get_evader_obs()
        else:
            return self._get_interceptor_obs()

    def _get_evader_obs(self):
        density = self._get_density(self.evader_pos)
        return np.array([
            self.evader_pos[0], self.evader_pos[1],
            self.evader_vel[0], self.evader_vel[1],
            self.goal[0], self.goal[1],
            density,
            self.interceptor_pos[0], self.interceptor_pos[1],
            float(self.detected),
        ], dtype=np.float32)

    def _get_interceptor_obs(self):
        density = self._get_density(self.interceptor_pos)
        return np.array([
            self.interceptor_pos[0], self.interceptor_pos[1],
            self.interceptor_vel[0], self.interceptor_vel[1],
            self.last_known_evader_pos[0], self.last_known_evader_pos[1],
            density,
            self.time_since_detected
        ], dtype=np.float32)

    def _get_density(self, pos):
        density = 0.0
        for civ in self.civilians:
            dist = np.linalg.norm(pos - civ["pos"])
            density += np.exp(-(dist**2) / (2 * 0.05**2))
        return float(np.clip(density, 0.0, 1.0))

    def _update_detection(self):
        dist = np.linalg.norm(self.interceptor_pos - self.evader_pos)
        density = self._get_density(self.evader_pos)
        speed = np.linalg.norm(self.evader_vel)

        base_radius = 0.2
        density_penalty = density * 0.1
        speed_bonus = (speed / 0.02) * 0.05
        self.current_detection_radius = max(0.01, base_radius - density_penalty + speed_bonus)
        self.detected = dist < self.current_detection_radius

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
                pygame.display.set_caption("MARL Maritime Env")
            else:
                self.screen = pygame.Surface((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        self.screen.fill((10, 22, 40))

        def to_px(pos):
            return int(pos[0] * self.screen_size), int((1 - pos[1]) * self.screen_size)

        for civ in self.civilians:
            civ_px = to_px(civ["pos"])
            pygame.draw.circle(self.screen, (150, 150, 150), civ_px, 6)

        pygame.draw.circle(self.screen, (0, 255, 0), to_px(self.goal), 15)

        color = (255, 0, 0) if self.detected else (255, 150, 150)
        pygame.draw.circle(self.screen, color, to_px(self.evader_pos), 8)

        int_px = to_px(self.interceptor_pos)
        pygame.draw.circle(self.screen, (255, 255, 0), int_px, 10)
        
        surface_alpha = pygame.Surface((self.screen_size, self.screen_size), pygame.SRCALPHA)
        radius_px = int(self.current_detection_radius * self.screen_size)
        pygame.draw.circle(surface_alpha, (255, 255, 0, 60), int_px, radius_px)
        self.screen.blit(surface_alpha, (0,0))

        if self.last_known_evader_pos[0] >= 0:
            last_px = to_px(self.last_known_evader_pos)
            pygame.draw.circle(self.screen, (255, 100, 0), last_px, 4, 1)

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
