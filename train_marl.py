import os
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from marl_maritime_env import MARLMaritimeEnv

def main():
    print("Initializing Multi-Agent RL Training...")

    # Load existing Evader model or create a new one
    evader_path = "evader_model.zip"
    if os.path.exists(evader_path):
        print("Loading pre-trained Evader model...")
        evader_model = PPO.load(evader_path)
    else:
        print("Creating new Evader model...")
        env_e = MARLMaritimeEnv(learning_agent="evader")
        evader_model = PPO("MlpPolicy", env_e, verbose=0)
        
    # Create Interceptor model
    interceptor_path = "interceptor_model.zip"
    if os.path.exists(interceptor_path):
        print("Loading pre-trained Interceptor model...")
        interceptor_model = PPO.load(interceptor_path)
    else:
        print("Creating new Interceptor model...")
        env_i = MARLMaritimeEnv(learning_agent="interceptor")
        interceptor_model = PPO("MlpPolicy", env_i, verbose=0)

    # Set up Loggers for plotting losses and rewards
    evader_logger = configure("marl_logs/evader", ["stdout", "csv", "tensorboard"])
    interceptor_logger = configure("marl_logs/interceptor", ["stdout", "csv", "tensorboard"])
    
    evader_model.set_logger(evader_logger)
    interceptor_model.set_logger(interceptor_logger)

    # Self-Play Loop
    iterations = 10  # Full-fledged training
    steps_per_iteration = 20000

    for i in range(iterations):
        print(f"\n--- MARL Iteration {i+1}/{iterations} ---")
        
        # 1. Train Interceptor against Evader
        print("Training Interceptor (Evader is frozen)...")
        env_i = MARLMaritimeEnv(learning_agent="interceptor")
        env_i.set_opponent_model(evader_model)
        interceptor_model.set_env(env_i)
        interceptor_model.learn(total_timesteps=steps_per_iteration)
        interceptor_model.save(interceptor_path)
        
        # 2. Train Evader against Interceptor
        print("Training Evader (Interceptor is frozen)...")
        env_e = MARLMaritimeEnv(learning_agent="evader")
        env_e.set_opponent_model(interceptor_model)
        evader_model.set_env(env_e)
        evader_model.learn(total_timesteps=steps_per_iteration)
        evader_model.save(evader_path)

    print("\nAdvanced MARL Training completed successfully!")

if __name__ == "__main__":
    main()
